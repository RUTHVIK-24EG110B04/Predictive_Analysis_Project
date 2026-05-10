import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load Dataset
data = pd.read_csv("dataset/dataset_sales.csv")

# Display Dataset
print("Dataset Preview:")
print(data.head())

# Features and Labels
X = data[['Month']]
y = data['Sales']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predict Test Data
predictions = model.predict(X_test)

# Model Evaluation
mse = mean_squared_error(y_test, predictions)

print("\nModel Accuracy Evaluation")
print("Mean Squared Error:", mse)

# Future Predictions
future_months = pd.DataFrame({
    'Month': [13, 14, 15, 16]
})

future_predictions = model.predict(future_months)

print("\nFuture Sales Predictions")

for month, prediction in zip(
    future_months['Month'],
    future_predictions
):
    print(f"Month {month}: {prediction:.2f}")

# Visualization
plt.figure(figsize=(10, 6))

# Actual Data
plt.scatter(
    X,
    y,
    label='Actual Sales'
)

# Regression Line
plt.plot(
    X,
    model.predict(X),
    linewidth=2,
    label='Prediction Line'
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Predictive Analytics - Sales Forecasting")
plt.legend()

plt.show()