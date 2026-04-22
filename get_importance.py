import joblib
import pandas as pd

model = joblib.load('model.joblib')
features = joblib.load('features.joblib')
importances = model.feature_importances_
importance_df = pd.DataFrame({'feature': features, 'importance': importances}).sort_values(by='importance', ascending=False)
importance_df.head(10).to_csv('top_features.csv')
print("Top 10 features saved.")
