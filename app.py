from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load trained pipeline + dataframe
pipe = joblib.load("pipe.pkl")   # pipeline
df = joblib.load("df.pkl")       # dataframe

print("Type of pipe:", type(pipe))
print("Type of df:", type(df))


@app.route('/')
def home():
    # Home page → empty form (no prediction yet)
    return render_template(
        "index.html",
        prediction_text="",
        companies=(df['Company'].unique()),
        types=(df['TypeName'].unique()),
        cpus=(df['Cpu brand'].unique()),
        gpus=(df['Gpu brand'].unique()),
        os_list=(df['os'].unique()),
                # initially empty
        
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect all form data
        form_data = request.form.to_dict()

        # Extract values
        Company = form_data['Company']
        TypeName = form_data['TypeName']
        Ram = int(form_data['Ram'])
        Weight = float(form_data['Weight'])
        touchscreen = 1 if form_data['Touchscreen'] == "Yes" else 0
        ips = 1 if form_data['Ips'] == "Yes" else 0
        screen_size = float(form_data['ScreenSize'])
        resolution = form_data['Resolution']
        Cpu = form_data['Cpu']
        hdd = int(form_data['HDD'])
        ssd = int(form_data['SSD'])
        gpu = form_data['Gpu']
        os_ = form_data['os']

        # Calculate PPI
        X_res = int(resolution.split('x')[0])
        Y_res = int(resolution.split('x')[1])
        ppi = ((X_res ** 2) + (Y_res ** 2)) ** 0.5 / screen_size

        # DataFrame for prediction
        query = pd.DataFrame({
            'Company': [Company],
            'TypeName': [TypeName],
            'Ram': [Ram],
            'Weight': [Weight],
            'Touchscreen': [touchscreen],
            'Ips': [ips],
            'ppi': [ppi],
            'Cpu brand': [Cpu],
            'HDD': [hdd],
            'SSD': [ssd],
            'Gpu brand': [gpu],
            'os': [os_]
        })

        # Prediction
        y_pred = pipe.predict(query)
        price = int(np.exp(y_pred[0]))  # reverse log transform

        return render_template(
            "index.html",
            prediction_text=f"💻 Predicted Laptop Price: ₹ {price:,}",
            companies=sorted(df['Company'].unique()),
            types=sorted(df['TypeName'].unique()),
            cpus=sorted(df['Cpu brand'].unique()),
            gpus=sorted(df['Gpu brand'].unique()),
            os_list=sorted(df['os'].unique()),
            form_data=form_data    # <-- pass back user input
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}",
            companies=sorted(df['Company'].unique()),
            types=sorted(df['TypeName'].unique()),
            cpus=sorted(df['Cpu brand'].unique()),
            gpus=sorted(df['Gpu brand'].unique()),
            os_list=sorted(df['os'].unique()),
            form_data=request.form.to_dict()   # preserve input even on error
        )


if __name__ == "__main__":
    app.run(debug=False)
