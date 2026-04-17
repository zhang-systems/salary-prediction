# model.py
# This file trains a Linear Regression model to predict salary based on years of experience.
# It loads the data, splits it into training/test sets, trains the model, and prints the learned slope and intercept.

import numpy as np               # Math operations
import pandas as pd              # Data processing
import matplotlib.pyplot as plt  # Data visualization

# Import methods
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("data/salary.csv")

# Extract x and y
x = data[["years_experience"]]
y = data["salary"]

# Split data: 90% training set, 10% test set
# x_train, y_train → training data
# x_test, y_test → test data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.1, random_state = 42)

# Create and train model
model = LinearRegression()       # Create a Linear Regression model
model.fit(x_train, y_train)      # Train the model with training data

# Print what the model learned
# coef = coefficient = slope (m)
# underscore _ = sklearn convention, means this value only exists after training
# [0] = coef_ is an array, get the first value (only one feature)
print("m (slope):", round(model.coef_[0], 2))
print("b (intercept):", round(model.intercept_, 2))