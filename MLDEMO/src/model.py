# Step 1: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Load the dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("Dataset shape:", df.shape)
print(df.head())

# Step 3: Check for missing values
print("\nMissing values:\n", df.isnull().sum())

# Step 4: Split features and target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 7: Train the model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Step 8: Make predictions
y_pred = model.predict(X_test_scaled)

# Step 9: Evaluate the model
print("\nModel Performance:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 10: Manual prediction (with feature names)
print("\n--- Manual Prediction ---")
user_input_df = pd.DataFrame([{
    "MedInc": 8.5,
    "HouseAge": 20,
    "AveRooms": 6.0,
    "AveBedrms": 1.0,
    "Population": 800,
    "AveOccup": 3.0,
    "Latitude": 34.05,
    "Longitude": -118.25
}])
user_input_scaled = scaler.transform(user_input_df)
predicted_price = model.predict(user_input_scaled)
print("Predicted House Price:", round(predicted_price[0], 2))
print("Price unit: $100,000s")

# Step 11: Visualization with different colors
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test, color="green", alpha=0.5, label="Actual Prices")
plt.scatter(y_test, y_pred, color="red", alpha=0.5, label="Predicted Prices")
plt.xlabel("Actual House Prices")
plt.ylabel("House Prices")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.grid(True)
plt.show()


