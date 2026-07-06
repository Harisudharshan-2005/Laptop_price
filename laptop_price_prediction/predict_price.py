import os
import pandas as pd
import joblib

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load model and encoders
data = joblib.load(os.path.join(script_dir, "model.pkl"))
model = data["model"]
encoders = data["encoders"]

print("=== Laptop Price Prediction System ===\n")

def get_choice_input(prompt, col):
    """Show numbered options and return the encoded value of the chosen one."""
    le = encoders[col]
    options = list(le.classes_)
    print(prompt)
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        choice = input("Enter number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            selected = options[int(choice) - 1]
            return le.transform([selected])[0]
        print(f"  Please enter a number between 1 and {len(options)}.")

def get_int_input(prompt):
    """Keep asking until a valid integer is entered."""
    while True:
        value = input(prompt).strip()
        if value.isdigit():
            return int(value)
        print(f"  Invalid input '{value}'. Please enter a whole number (e.g. 8).")

def get_float_input(prompt):
    """Keep asking until a valid float is entered."""
    while True:
        value = input(prompt).strip()
        try:
            return float(value)
        except ValueError:
            print(f"  Invalid input '{value}'. Please enter a decimal number (e.g. 1.5).")

# Collect inputs via numbered menus for categorical fields
brand_enc = get_choice_input("Select Brand:", "Brand")
proc_enc  = get_choice_input("Select Processor:", "Processor")
ram       = get_int_input("Enter RAM in GB (e.g. 4, 8, 16, 32): ")
ssd       = get_int_input("Enter SSD in GB (e.g. 0, 128, 256, 512, 1000): ")
hdd       = get_int_input("Enter HDD in GB (e.g. 0, 500, 1000): ")
gpu_enc   = get_choice_input("Select GPU:", "GPU")
weight    = get_float_input("Enter Weight in kg (e.g. 1.5): ")
os_enc    = get_choice_input("Select Operating System:", "OperatingSystem")

# Build input dataframe (column order must match training data)
input_df = pd.DataFrame([[brand_enc, proc_enc, ram, ssd, hdd, gpu_enc, weight, os_enc]],
                        columns=["Brand", "Processor", "RAM", "SSD", "HDD", "GPU", "Weight", "OperatingSystem"])

# Predict and display result
predicted_price = model.predict(input_df)[0]
print(f"\nPredicted Laptop Price: ₹{predicted_price:,.0f}")
