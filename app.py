from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load the model
model = pickle.load(open("insurance_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        # Collect form data
        age = int(request.form["age"])
        sex = request.form["sex"]
        bmi = float(request.form["bmi"])
        children = int(request.form["children"])
        smoker = request.form["smoker"]
        region = request.form["region"]

        # Encode categorical values
        sex = 0 if sex == "male" else 1
        smoker = 0 if smoker == "yes" else 1
        region_map = {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}
        region = region_map[region]

        # Prepare input
        input_data = np.array([[age, sex, bmi, children, smoker, region]])
        prediction = model.predict(input_data)[0]

        # Show result in Indian Rupees
        return render_template("index.html", prediction_text=f"💵 Estimated Charges: ₹{prediction:,.2f}")

if __name__ == "__main__":
    app.run(debug=True)
