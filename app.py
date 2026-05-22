from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/house_model.pkl")
columns = joblib.load("models/columns.pkl")

locations = sorted([
    col.replace("location_", "")
    for col in columns
    if col.startswith("location_")
])


@app.route('/')
def home():
    return render_template("index.html", locations=locations)


@app.route('/predict', methods=['POST'])
def predict():
    location = request.form['location']
    sqft = float(request.form['sqft'])
    bath = int(request.form['bath'])
    bhk = int(request.form['bhk'])

    input_data = pd.DataFrame(columns=columns)
    input_data.loc[0] = 0

    input_data['total_sqft'] = sqft
    input_data['bath'] = bath
    input_data['bhk'] = bhk

    location_col = f'location_{location}'
    if location_col in input_data.columns:
        input_data[location_col] = 1

    prediction = model.predict(input_data)[0]

    return render_template(
        "index.html",
        locations=locations,
        prediction_text=f"Estimated Price: ₹ {round(prediction, 2)} Lakhs"
    )


if __name__ == "__main__":
    app.run(debug=True)