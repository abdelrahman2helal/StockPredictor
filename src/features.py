import pandas as pd
import numpy as np

def build_features(df):
 
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    data = df.copy()

    
    data['MA5'] = data['Close'].rolling(5).mean()
    data['MA10'] = data['Close'].rolling(10).mean()
    data['Return'] = data['Close'].pct_change()
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Price_vs_MA5'] = data['Close'] / data['MA5']

   
    data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)

   
    data.dropna(inplace=True)

    features = ['MA5', 'MA10', 'Return', 'Volume_Change', 'Price_vs_MA5']
    X = data[features].values
    y = data['Target'].values

    return X, y, data