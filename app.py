from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    severity = ""
    confidence = ""

    if request.method == "POST":

        text = request.form["text"]

        # Convert text to vector
        text_vec = vectorizer.transform([text])

        # Prediction
        prediction = model.predict(text_vec)[0]

        # Probability (confidence)
        prob = model.predict_proba(text_vec)
        confidence = round(max(prob[0]) * 100, 2)

        if prediction == 1:

            result = "⚠️ Cyberbullying Detected"

            # Severity level logic
            if confidence < 70:
                severity = "Mild"
            elif confidence < 85:
                severity = "Moderate"
            else:
                severity = "Severe"

        else:
            result = "✅ Safe Post"
            severity = "None"

    return render_template(
        "index.html",
        result=result,
        severity=severity,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)