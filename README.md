# Stock Market Direction Predictor

A machine learning project that predicts whether Apple (AAPL) stock 
will go UP or DOWN the next trading day using Logistic Regression 
built from scratch.

## Concepts Used
- Logistic Regression (from scratch with NumPy)
- Gradient Descent with regularization
- Feature Engineering on financial data
- Train/Test split evaluation

## Features Used
- 5-day & 10-day Moving Averages
- Daily Return %
- Volume Change %
- Price vs Moving Average ratio

## How to Run

### Install dependencies
pip install numpy pandas matplotlib yfinance scikit-learn

### Run the model
python main.py

## Project Structure
stock-predictor/
├── data/               # Downloaded stock data (auto-generated)
├── notebooks/          # Jupyter exploration notebook
├── src/
│   ├── model.py        # Logistic regression, cost, gradient
│   ├── features.py     # Feature engineering
│   └── train.py        # Training loop
└── main.py             # Main entry point

## Results
- Test Accuracy: ~54% (beats random 50% baseline)
- Trained on 5 years of AAPL data (2019–2024)

## Built With
- Python
- NumPy
- Pandas
- Matplotlib
- yFinance
