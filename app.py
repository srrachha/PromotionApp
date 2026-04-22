from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and artifacts
model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')
label_encoders = joblib.load('label_encoders.joblib')
features = joblib.load('features.joblib')

# Selected important features for UI
NEEDED_FEATURES = [
    'performance_score', 'kpi_achievement_percent', 'years_since_last_promotion',
    'projects_completed', 'avg_monthly_hours', 'leadership_score',
    'innovation_score', 'skill_assessment_score', 'department', 'education_level'
]

# Prototypical defaults for other 33 features (based on dataset medians/modes)
DEFAULTS = {
    'age': 35, 'gender': 'Male', 'marital_status': 'Married', 'city_tier': 'Tier1',
    'employment_type': 'Full-time', 'years_at_company': 7, 'years_in_current_role': 4,
    'team_size': 8, 'performance_last_year': 80, 'performance_two_years_ago': 75,
    'manager_rating': 4, 'peer_feedback_score': 4.0, 'problem_solving_score': 4,
    'overtime_hours': 10, 'tasks_completed': 100, 'deadline_adherence_rate': 90,
    'meeting_hours_per_month': 20, 'remote_work_ratio': 0.3, 'training_hours_last_year': 30,
    'certifications_count': 1, 'cross_department_projects': 1, 'mentoring_sessions': 2,
    'salary': 75000, 'salary_increase_percent': 6, 'bonus_last_year': 5000,
    'stock_options': 50, 'attendance_rate': 97, 'late_days': 1,
    'employee_engagement_score': 4.2, 'job_satisfaction_score': 3.8, 'internal_mobility_score': 3,
    'training_hours': 40, 'tasks_assigned': 120 # Fallbacks
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        user_input = request.json
        
        # Merge user input with defaults
        final_data = DEFAULTS.copy()
        final_data.update(user_input)
        
        input_df = pd.DataFrame([final_data])
        
        # Preprocess categorical columns
        for col, le in label_encoders.items():
            if col in input_df.columns:
                val = str(input_df[col].iloc[0])
                if val in le.classes_:
                    input_df[col] = le.transform([val])[0]
                else:
                    input_df[col] = 0 
        
        # Ensure all training features are present (handle any missing ones from DEFAULTS)
        for col in features:
            if col not in input_df.columns:
                input_df[col] = 0
                
        # Reorder columns to match training
        input_df = input_df[features]
        
        # Scale
        input_scaled = scaler.transform(input_df)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'probability': float(probability),
            'status': 'Highly Likely' if prediction == 1 else 'Likely Not Promoted'
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
