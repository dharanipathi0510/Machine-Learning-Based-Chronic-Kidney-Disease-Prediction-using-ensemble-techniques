from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model & scaler
model = pickle.load(open('Kidney_Model.pkl', 'rb'))
scaler = pickle.load(open('Scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        sg = float(request.form['sg'])
        hemo = float(request.form['hemo'])
        rbcc = float(request.form['rbcc'])
        htn = int(request.form['htn'])

        # Arrange input
        values = np.array([[sg, hemo, rbcc, htn]])

        # Apply scaling
        values_scaled = scaler.transform(values)

        # Prediction
        prediction = model.predict(values_scaled)[0]
        probability = round(model.predict_proba(values_scaled)[0][1] * 100, 2)

        return render_template(
            'result.html',
            prediction=prediction,
            probability=probability
        )

    except Exception as e:
        return render_template(
            'result.html',
            prediction=-1,
            probability=0
        )


if __name__ == "__main__":
    app.run(debug=True)