# Salary Prediction - Linear Regression

A beginner machine learning project that predicts salary based on years of experience using Linear Regression.

## Project Structure

```
salary-prediction/
├── data/
│   └── salary.csv
├── src/
│   ├── utils.py
│   ├── model.py
│   └── train.py
├── results/
│   └── fit.png
├── requirements.txt
└── README.md
```

## What I Learned

- **y = mx + b**: The formula behind Linear Regression
- **MSE (Mean Squared Error)**: How to measure model performance
- **Gradient Descent**: How the model learns the best m and b
- **EDA**: Visualizing data with scatter plots before training
- **Model Evaluation**: Using R² Score and MSE to evaluate predictions

## Tech Stack

- **NumPy** - Math operations
- **Pandas** - Data processing
- **Matplotlib** - Data visualization
- **Scikit-learn** - Machine learning model

## How to Run

1. Clone this repository
```bash
git clone https://github.com/yourusername/salary-prediction.git
cd salary-prediction
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run EDA (scatter plot)
```bash
python src/utils.py
```

4. Train model and visualize results
```bash
python src/train.py
```

## Results

- **R² Score**: 0.99
- **MSE**: 2,768,616.23

The model explains 99% of the variance in salary based on years of experience.

## Dataset

10 sample data points with two features:
- `years_experience`: Years of work experience (1-10)
- `salary`: Annual salary (30,000 - 80,000)
