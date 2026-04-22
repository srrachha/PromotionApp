import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load data
df = pd.read_csv('employee_promotion_prediction.csv')

print("Columns:", df.columns.tolist())
print("Shape:", df.shape)
print("Empty values:", df.isnull().sum().sum())

# Drop ID if exists
if 'employee_id' in df.columns:
    df = df.drop('employee_id', axis=1)

# Handle categorical variables
le = {}
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le[col] = LabelEncoder()
    df[col] = le[col].fit_transform(df[col].astype(str))

# Handle missing values (simple approach for now)
df = df.fillna(df.mean())

# Split data
X = df.drop('promoted', axis=1)
y = df['promoted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save artifacts
joblib.dump(model, 'model.joblib')
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(le, 'label_encoders.joblib')
joblib.dump(X.columns.tolist(), 'features.joblib')

print("Model and artifacts saved successfully!")
