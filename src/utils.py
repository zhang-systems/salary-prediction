# utils.py
# This file loads the salary dataset and creates a scatter plot for Exploratory Data Analysis (EDA).

import numpy as np               # Math operations
import pandas as pd              # Data processing
import matplotlib.pyplot as plt  # Data visualization

# Load data
data = pd.read_csv("data/salary.csv")
print(data)

# Step 1: Extract two columns
x = data["years_experience"]
y = data["salary"]

# Step 2: Create scatter plot
plt.scatter(x, y)

# Step 3: Add labels
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")

# Step 4: Display chart
plt.show()