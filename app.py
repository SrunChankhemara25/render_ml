from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        previous_score = float(request.form["previous_score"])

        features = [[study_hours, attendance, previous_score]]
        result = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        if result == 1:
            prediction = "PASS"
            confidence = round(probability[1] * 100, 1)
        else:
            prediction = "FAIL"
            confidence = round(probability[0] * 100, 1)

    except Exception as e:
        prediction = "Error"
        confidence = 0

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        study_hours=study_hours,
        attendance=attendance,
        previous_score=previous_score
    )

if __name__ == "__main__":
    app.run(debug=True)