from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import requests
import time

app = Flask(__name__)

# Load dataset
df = pd.read_csv('plant_growth_dataset.csv')

# One-hot encode soil type
df = pd.get_dummies(df, columns=['Soil_Type'])

# Separate features and target
X = df.drop(columns=['Plant'])
y = df['Plant']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Get list of all feature columns
feature_names = X_train.columns

# Map numeric labels to plant names (if needed)
def get_label(prediction):
    label_mapping = {
        0: 'Tomato',
        1: 'Lettuce',
        2: 'Cucumber',
        3: 'Carrot',
        4: 'Potato',
        5: 'Spinach'
    }
    return label_mapping.get(prediction, "Unknown")

# Prediction function
def predict_plant(N, P, K, humidity, temperature, soil_type, pH):
    input_data = {
        'N': [N],
        'P': [P],
        'K': [K],
        'Humidity': [humidity],
        'Temperature': [temperature],
        'pH': [pH]
    }

    # Add one-hot encoded soil types with default 0
    for col in feature_names:
        if col.startswith('Soil_Type_'):
            input_data[col] = [1 if col == f'Soil_Type_{soil_type}' else 0]

    # Build DataFrame and ensure all columns are present
    input_df = pd.DataFrame(input_data)
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_names]

    # Predict
    prediction = rf_model.predict(input_df)[0]

    # If label is numeric, map to name
    return get_label(prediction)

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        humidity = float(request.form['humidity'])
        temperature = float(request.form['temperature'])
        soil_type = request.form['soil_type']
        pH = float(request.form['pH'])

        predicted_plant = predict_plant(N, P, K, humidity, temperature, soil_type, pH)
        return render_template('result.html', predicted_plant=predicted_plant)

    except Exception as e:
        return render_template('error.html', error_message=str(e))

if __name__ == '__main__':
    app.run(debug=True)
