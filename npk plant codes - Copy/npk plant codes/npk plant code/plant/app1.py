from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import requests
import os

app = Flask(__name__)

# --- Load dataset ---
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, 'plant_growth_extended_dataset.csv')
df = pd.read_csv(csv_path)
df = pd.get_dummies(df, columns=['Soil_Type'])

X = df.drop(columns=['Plant', 'Fertilizer', 'Region', 'Pesticide'])
y = df['Plant']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

feature_names = X_train.columns

plant_info = df.groupby('Plant').agg({
    'Fertilizer': lambda x: x.mode()[0],
    'Region': lambda x: x.mode()[0],
    'Pesticide': lambda x: x.mode()[0]
}).to_dict(orient='index')

# --- Blynk integration ---
BLYNK_AUTH = 'Ru2tqir5jfUBNQ7oMiJE7GoJJ-wPKHh6'
VIRTUAL_PIN_TEMP = 1
VIRTUAL_PIN_HUM = 2

def get_blynk_value(pin):
    url = f'https://blynk.cloud/external/api/get?token={BLYNK_AUTH}&v{pin}'
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return response.text.strip()
        else:
            print(f"Blynk error: {response.status_code}")
    except requests.RequestException as e:
        print(f"Blynk request failed: {e}")
    return None

def predict_plant(N, P, K, humidity, temperature, soil_type, pH):
    input_data = {
        'N': [N],
        'P': [P],
        'K': [K],
        'Humidity': [humidity],
        'Temperature': [temperature],
        'pH': [pH]
    }
    for col in feature_names:
        if col.startswith('Soil_Type_'):
            input_data[col] = [1 if col == f'Soil_Type_{soil_type}' else 0]

    input_df = pd.DataFrame(input_data)
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_names]

    prediction = rf_model.predict(input_df)[0]
    return prediction

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/retrieve-data')
def retrieve_data():
    temperature = get_blynk_value(VIRTUAL_PIN_TEMP)
    humidity = get_blynk_value(VIRTUAL_PIN_HUM)
    return jsonify({
        'temperature': temperature,
        'humidity': humidity
    })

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

        fert = plant_info[predicted_plant]['Fertilizer']
        region = plant_info[predicted_plant]['Region']
        pesticide = plant_info[predicted_plant]['Pesticide']

        image_url = None
        if predicted_plant in ['Tomato', 'Lettuce', 'Cucumber', 'Carrot', 'Potato', 'Spinach']:
            image_url = f"/static/images/{predicted_plant.lower()}.jpg"

        return render_template('result.html',
                               predicted_plant=predicted_plant,
                               fertilizer=fert,
                               region=region,
                               pesticide=pesticide,
                               image_url=image_url)
    except Exception as e:
        return render_template('error.html', error_message=str(e))

if __name__ == '__main__':
    app.run(debug=True)
