from flask import Flask, render_template, request
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("minmaxscaler.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect inputs from form
        N = float(request.form["Nitrogen"])
        P = float(request.form["Phosporus"])
        K = float(request.form["Potassium"])
        temperature = float(request.form["Temperature"])
        humidity = float(request.form["Humidity"])
        ph = float(request.form["Ph"])
        rainfall = float(request.form["Rainfall"])

        # Validate pH
        if ph < 1 or ph > 10:
            return render_template(
                "index.html",
                result="⚠️ Warning: pH should be between 1 and 10!"
            )

        # Make prediction
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features = scaler.transform(features)
        prediction = model.predict(features)[0]

        return render_template(
            "index.html",
            result=prediction
        )
    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
