# train.py
# This file trains the model, visualizes the regression line, and evaluates model performance using R² and MSE.

import numpy as np              # Math operations
import pandas as pd             # Data processing
import matplotlib.pyplot as plt # Data visualization

# Import methods
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data
data = pd.read_csv("data/salary.csv")

# Extract x and y
x = data[["years_experience"]]
y = data["salary"]

# Split data: 80% training set, 20% test set
# x_train, y_train → training data
# x_test, y_test → test data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

# Create and train model
model = LinearRegression()       # Create a Linear Regression model
model.fit(x_train, y_train)      # Train the model with training data

# Get predicted values
y_pred = model.predict(x)

# Plot scatter chart and regression line
plt.scatter(x, y)                        # Plot real data points
plt.plot(x, y_pred, color = "red")       # Plot predicted regression line

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")

plt.savefig("results/fit.png")           # Save chart to results folder
plt.show()

# Step 4: Evaluate model performance
# R² Score — how much of the data variance the model explains (closer to 1 is better)
# MSE — prediction error (smaller is better)
print("R² Score:", round(r2_score(y_test, model.predict(x_test)), 2))
print("Mean Squared Error(MSE):", round(mean_squared_error(y_test, model.predict(x_test)), 2))