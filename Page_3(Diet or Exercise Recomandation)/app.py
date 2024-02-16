# from typing import MutableMapping
# from flask import Flask, render_template, request
# import jsonify
# import requests
# import pickle
# import pandas as pd
# import numpy as np
# import sklearn
# import matplotlib
# from sklearn.preprocessing import StandardScaler
# app = Flask(__name__)

# model = pickle.load(open('recommendation_model.pkl', 'rb'))
# @app.route('/', methods=['GET'])
# def Home():
#     return render_template('index.html')

# standard_to = StandardScaler()
# @app.route('/predict',methods=['POST'])
# def predict():
#     if request.method == 'POST':
#         age = float(request.form['age'])
    
#         gender = request.form['gender']
#         print(gender)
#         if(gender == 'Male'):
#             gender = 1
        
#         else:
#             gender = 0

#         Depression = request.form['Depression']
#         if(Depression == 'Mild_Depression'):
#             Mild_Depression = 1
#             Minimal_Depression = 0
#             Moderate_Depression = 0
#             Moderately_Severe_Depression = 0
#             Severe_Depression = 0
        
#         elif(Depression == 'Minimal_Depression'):
#             Mild_Depression = 0
#             Minimal_Depression = 1
#             Moderate_Depression = 0
#             Moderately_Severe_Depression = 0
#             Severe_Depression = 0
        
#         elif(Depression == 'Moderate_Depression'):
#             Mild_Depression = 0
#             Minimal_Depression = 0
#             Moderate_Depression = 1
#             Moderately_Severe_Depression = 0
#             Severe_Depression = 0

#         if(Depression == 'Moderately_Severe_Depression'):
#             Mild_Depression = 0
#             Minimal_Depression = 0
#             Moderate_Depression = 0
#             Moderately_Severe_Depression = 1
#             Severe_Depression = 0

#         else:
#             Mild_Depression = 0
#             Minimal_Depression = 0
#             Moderate_Depression = 0
#             Moderately_Severe_Depression = 0
#             Severe_Depression = 1

               
#         print("Donne")
#         recommendation = model.predict([[age , gender,Depression]])
#         print("Done")
#         return render_template('index.html', prediction=recommendation)
    

                
# if __name__=="__main__":
#     app.run(debug=True)

from flask import Flask, render_template, request
import pickle
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and label encoders
with open('recommendation_model.pkl', 'rb') as model_file:
    model = joblib.load(model_file)

@app.route('/', methods=['GET'])
def Home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        age = float(request.form['age'])
        gender = request.form['gender']
        depression = request.form['Depression']

        # Encode gender
        gender_encoded = 1 if gender == 'Male' else 0

        # Encode depression levels
        depression_encoded = 0  # Default value
        if depression == 'Mild_Depression':
            depression_encoded = 1
        elif depression == 'Minimal_Depression':
            depression_encoded = 2
        elif depression == 'Moderate_Depression':
            depression_encoded = 3
        elif depression == 'Moderately_Severe_Depression':
            depression_encoded = 4
        elif depression == 'Severe_Depression':
            depression_encoded = 5

        input_features = np.array([[age, gender_encoded, depression_encoded]])

        # Make prediction
        recommendation = model.predict(input_features)[0]

        return render_template('index.html', prediction=recommendation)

if __name__ == "__main__":
    app.run(debug=True)
