# from flask import Flask, render_template, request
# import joblib
# import numpy as np

# app = Flask(__name__)

# # Load trained model
# model = joblib.load('best_linear_model.pkl')
# scaler = joblib.load('scaler.pkl')

# @app.route('/', methods=['GET', 'POST'])
# def index():
#     if request.method == 'POST':
#         features = [
#             float(request.form['age']),
#             1 if request.form['gender'] == 'Male' else 0,
#             float(request.form['study_hours']),
#             float(request.form['social_media_hours']),
#             float(request.form['netflix_hours']),
#             1 if request.form['part_time_job'] == 'Yes' else 0,
#             float(request.form['attendance']),
#             float(request.form['sleep_hours']),
#             float(request.form['mental_health']),
#             1 if request.form['extracurricular'] == 'Yes' else 0
#         ]
#         prediction = model.predict([features])[0]
#         return render_template('index.html', prediction=round(prediction, 2))
#     return render_template('index.html', prediction=None)

# if __name__ == '__main__':
#     app.run(debug=True)

from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model and the scaler
model = joblib.load('best_linear_model.pkl')  
scaler = joblib.load('scaler.pkl')       

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            
            data = [
                float(request.form['age']),
                int(request.form['gender']),
                float(request.form['study_hours']),
                float(request.form['social_media_hours']),
                float(request.form['netflix_hours']),
                int(request.form['part_time_job']),
                float(request.form['attendance']),
                float(request.form['sleep_hours']),
                float(request.form['mental_health']),
                int(request.form['extracurricular'])
            ]

            # Convert input to DataFrame with column names
            columns = [
                'age', 'gender', 'study_hours_per_day', 'social_media_hours',
                'netflix_hours', 'part_time_job', 'attendance_percentage',
                'sleep_hours', 'mental_health_rating', 'extracurricular_participation'
            ]
            input_df = pd.DataFrame([data], columns=columns)

            # Scale the input
            input_scaled = scaler.transform(input_df)

            # Predict exam score
            prediction = model.predict(input_scaled)
            predicted_score = round(prediction[0], 2)

            return render_template('index.html', prediction=predicted_score)

        except Exception as e:
            return f"Error during prediction: {e}"

if __name__ == '__main__':
    app.run(debug=True)
