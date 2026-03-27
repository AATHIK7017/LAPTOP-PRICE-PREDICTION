from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and encoders
model = None
label_encoders = {}
feature_columns = []
unique_values = {}

def train_model():
    """Train the Multiple Linear Regression model"""
    global model, label_encoders, feature_columns, unique_values
    
    # Load the dataset
    df = pd.read_csv('laptop_price.csv', encoding="latin1")
    
    # Store unique values for dropdown options
    unique_values = {
        'Company': sorted(df['Company'].unique().tolist()),
        'Product': sorted(df['Product'].unique().tolist()),
        'TypeName': sorted(df['TypeName'].unique().tolist()),
        'ScreenResolution': sorted(df['ScreenResolution'].unique().tolist()),
        'Cpu': sorted(df['Cpu'].unique().tolist()),
        'Gpu': sorted(df['Gpu'].unique().tolist()),
        'OpSys': sorted(df['OpSys'].unique().tolist())
    }
    
    # Prepare features for encoding
    categorical_columns = ['Company', 'Product', 'TypeName', 'ScreenResolution', 'Cpu', 'Gpu', 'OpSys']
    
    # Create label encoders for categorical variables
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Convert Ram and Memory to numeric (remove units)
    df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)
    # Robustly parse `Memory` column which can contain multiple parts (e.g. "128GB SSD + 1TB HDD").
    # Convert TB -> GB and sum parts (so "128GB + 1TB" becomes 1128 for example).
    import re

    def parse_memory(mem_str: str) -> int:
        if pd.isna(mem_str):
            return 0
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*(TB|GB)", mem_str.upper())
        total_gb = 0
        for amount, unit in parts:
            try:
                value = float(amount)
            except ValueError:
                continue
            if unit == 'TB':
                total_gb += int(value * 1000)
            else:
                total_gb += int(value)
        return total_gb

    df['Memory'] = df['Memory'].astype(str).apply(parse_memory)
    
    # Convert Weight to numeric (remove 'kg')
    df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)
    
    # Convert Inches to float
    df['Inches'] = df['Inches'].astype(float)
    
    # Convert Price to INR (assuming 1 EUR = 90 INR approximately)
    df['Price_INR'] = df['Price_euros'] * 90
    
    # Select features and target
    # Use the actual column name 'ScreenResolution' from CSV (was mismatched previously)
    feature_columns = ['Company', 'Product', 'TypeName', 'Inches', 'ScreenResolution', 
                      'Cpu', 'Ram', 'Memory', 'Gpu', 'OpSys', 'Weight']
    X = df[feature_columns]
    y = df['Price_INR']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Print model score
    score = model.score(X_test, y_test)
    print(f"Model R² Score: {score:.4f}")

@app.route('/')
def home():
    """Render the input form"""
    # Render the (created) input form template. Keep template name simple and predictable.
    return render_template('input_form.html', 
                         companies=unique_values.get('Company', []),
                         products=unique_values.get('Product', []),
                         types=unique_values.get('TypeName', []),
                         screen_res=unique_values.get('ScreenResolution', []),
                         cpus=unique_values.get('Cpu', []),
                         gpus=unique_values.get('Gpu', []),
                         opsys=unique_values.get('OpSys', []))

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        company = request.form['company']
        product = request.form['product']
        type_name = request.form['type_name']
        inches = float(request.form['inches'])
        screen_res = request.form['screen_res']
        cpu = request.form['cpu']
        ram = int(request.form['ram'])
        memory = int(request.form['memory'])
        gpu = request.form['gpu']
        opsys = request.form['opsys']
        weight = float(request.form['weight'])
        
        # Encode categorical variables
        company_encoded = label_encoders['Company'].transform([company])[0]
        
        # Handle product encoding (might be new product)
        try:
            product_encoded = label_encoders['Product'].transform([product])[0]
        except:
            product_encoded = 0  # Default value for unknown products
        
        type_encoded = label_encoders['TypeName'].transform([type_name])[0]
        # encode screen resolution using label encoder if available
        try:
            screen_encoded = label_encoders['ScreenResolution'].transform([screen_res])[0]
        except Exception:
            screen_encoded = 0
        cpu_encoded = label_encoders['Cpu'].transform([cpu])[0]
        gpu_encoded = label_encoders['Gpu'].transform([gpu])[0]
        opsys_encoded = label_encoders['OpSys'].transform([opsys])[0]
        
        # Create feature array
        features = np.array([[company_encoded, product_encoded, type_encoded, inches, 
                            screen_encoded, cpu_encoded, ram, memory, gpu_encoded, 
                            opsys_encoded, weight]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Format prediction
        predicted_price = f"₹{prediction:,.2f}"
        
        # Prepare feature display
        feature_dict = {
            'Company': company,
            'Product': product,
            'Type': type_name,
            'Screen Size': f"{inches} inches",
            'Screen Resolution': screen_res,
            'CPU': cpu,
            'RAM': f"{ram} GB",
            'Memory': f"{memory} GB",
            'GPU': gpu,
            'Operating System': opsys,
            'Weight': f"{weight} kg"
        }
        
        return render_template('result.html', 
                             prediction=predicted_price,
                             features=feature_dict)
    
    except Exception as e:
        return render_template('result.html',
                     prediction=f"Error: {str(e)}",
                     features={})

if __name__ == '__main__':
    print("Training the model...")
    train_model()
    print("Model training completed!")
    print("Starting Flask application...")
    app.run(debug=True)