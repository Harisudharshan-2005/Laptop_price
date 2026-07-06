# Laptop Price Prediction System

A terminal-based Machine Learning project that predicts laptop prices based on specifications using a Random Forest Regressor.

## Project Structure

```
laptop_price_prediction/
    dataset.csv       - Sample laptop dataset (32 rows)
    train_model.py    - Trains the ML model and saves it as model.pkl
    predict_price.py  - Loads the model and predicts price from user input
    requirements.txt  - Python dependencies
    README.md         - Project documentation
```

## Installation

Make sure Python 3.7+ is installed, then run:

```bash
pip install -r requirements.txt
```

## How to Train the Model

Navigate to the project folder and run:

```bash
python train_model.py
```

This will:
- Load and preprocess `dataset.csv`
- Train a RandomForestRegressor
- Print the Mean Absolute Error on the test set
- Save the trained model as `model.pkl`

## How to Run Prediction

After training, run:

```bash
python predict_price.py
```

You will be prompted to enter laptop specifications:

```
Enter Brand (e.g. Dell, HP, Lenovo, Apple, Asus, Acer): Dell
Enter Processor (e.g. i3, i5, i7, M1, M2): i5
Enter RAM in GB (e.g. 4, 8, 16, 32): 8
Enter SSD in GB (e.g. 0, 128, 256, 512, 1000): 512
Enter HDD in GB (e.g. 0, 500, 1000): 0
Enter GPU (e.g. Intel, Nvidia, AppleGPU): Intel
Enter Weight in kg (e.g. 1.5): 1.5
Enter Operating System (e.g. Windows, MacOS): Windows

Predicted Laptop Price: ₹55,000
```

## Notes

- Valid input values are limited to those present in `dataset.csv`
- If you enter an unknown value, the system will show valid options
