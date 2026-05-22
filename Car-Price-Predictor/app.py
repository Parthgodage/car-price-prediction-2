from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open('LinearRegressionModel.pkl', 'rb'))

# Load dataset
car = pd.read_csv('quikr_car.csv')

# Clean dataset
car = car[car['year'].astype(str).str.isnumeric()]
car['year'] = car['year'].astype(int)

# Dropdown data
companies = sorted(car['company'].dropna().unique())
car_models = sorted(car['name'].dropna().unique())
years = sorted(car['year'].unique(), reverse=True)
fuel_types = sorted(car['fuel_type'].dropna().unique())

# Home page
@app.route('/')
def index():
    return render_template(
        'index.html',
        companies=companies,
        car_models=car_models,
        years=years,
        fuel_types=fuel_types
    )

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    company = request.form.get('company')
    car_model = request.form.get('car_models')
    year = int(request.form.get('year'))
    fuel_type = request.form.get('fuel_type')
    kms_driven = int(request.form.get('kilo_driven'))

    # Create dataframe
    input_df = pd.DataFrame(
        [[car_model, company, year, kms_driven, fuel_type]],
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
    )

    # Predict price
    prediction = model.predict(input_df)

    return render_template(
        'result.html',
        prediction=round(prediction[0], 2)
    )

# Run app
if __name__ == '__main__':
    app.run(debug=True)