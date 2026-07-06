import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# Handle missing values
df.fillna(df.mode().iloc[0], inplace=True)

# Encode categorical columns
categorical_cols = ["Brand", "Processor", "GPU", "OperatingSystem"]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le  # Save each encoder for use during prediction

# Features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Model trained successfully!")
print(f"Mean Absolute Error on test set: ₹{mae:,.0f}")

# Save model and encoders together
joblib.dump({"model": model, "encoders": encoders}, "model.pkl")
print("Model saved as model.pkl")
