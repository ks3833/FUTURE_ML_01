import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("superstore.csv", encoding='latin1')

# Display first 5 rows
print(df.head())

# Check columns
print(df.columns)

# Convert Order Date column into datetime
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Create new date features
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Day'] = df['Order Date'].dt.day

# Features and target
X = df[['Year', 'Month', 'Day']]
y = df['Sales']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE:", mae)
print("RMSE:", rmse)

# Visualization
plt.figure(figsize=(10,5))

plt.plot(y_test.values[:50], label='Actual Sales')
plt.plot(predictions[:50], label='Predicted Sales')

plt.title("Sales Forecasting")
plt.xlabel("Samples")
plt.ylabel("Sales")

plt.legend()

plt.show()
future_dates = pd.DataFrame({
    'Year': [2025, 2025, 2025],
    'Month': [1, 2, 3],
    'Day': [1, 1, 1]
})

future_predictions = model.predict(future_dates)

print("Future Sales Predictions:")
print(future_predictions)
