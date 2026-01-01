import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.feature_selection import SelectFromModel

# 1. Load Data
def load_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y %H:%M:%S')
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)
    return df

# 2. Feature Engineering
def compute_rsi(series, period=14):
    delta = series.diff(1)
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_atr(df, period=14):
    high_low = df['H'] - df['L']
    high_close = np.abs(df['H'] - df['C'].shift())
    low_close = np.abs(df['L'] - df['C'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    return true_range.rolling(window=period).mean()

def add_features(df):
    print("Adding features...")
    df = df.copy()
    # Moving Averages
    df['SMA_10'] = df['C'].rolling(window=10).mean()
    df['SMA_50'] = df['C'].rolling(window=50).mean()
    df['SMA_200'] = df['C'].rolling(window=200).mean()
    
    # RSI
    df['RSI'] = compute_rsi(df['C'])
    
    # MACD
    ema12 = df['C'].ewm(span=12, adjust=False).mean()
    ema26 = df['C'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands
    df['BB_Mid'] = df['C'].rolling(window=20).mean()
    df['BB_Std'] = df['C'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + 2 * df['BB_Std']
    df['BB_Lower'] = df['BB_Mid'] - 2 * df['BB_Std']
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid']
    
    # ATR
    df['ATR'] = compute_atr(df)
    
    # Lagged Returns
    df['Log_Ret'] = np.log(df['C'] / df['C'].shift(1))
    for lag in [1, 2, 3, 5]:
        df[f'Log_Ret_Lag_{lag}'] = df['Log_Ret'].shift(lag)
        
    # Volume Change
    df['Vol_Change'] = df['V'].pct_change()
    df['Vol_MA_20'] = df['V'].rolling(window=20).mean()
    df['Vol_Ratio'] = df['V'] / df['Vol_MA_20']
    
    return df

# 3. Labeling
def create_labels(df, threshold=0.01): 
    print("Creating labels...")
    # Future return (next 5 days)
    df['Future_Ret'] = df['C'].shift(-5) / df['C'] - 1
    
    conditions = [
        (df['Future_Ret'] > threshold),
        (df['Future_Ret'] < -threshold)
    ]
    choices = [1, -1] # 1: Buy, -1: Sell, 0: Hold
    df['Target'] = np.select(conditions, choices, default=0)
    return df

# 4. Simulation / Backtest
def backtest(model, X_test, df_test, initial_capital=100000):
    print("Running backtest...")
    predictions = model.predict(X_test)
    df_test = df_test.copy()
    df_test['Signal'] = predictions
    
    cash = initial_capital
    position = 0 
    portfolio_values = []
    
    for i in range(len(df_test)):
        price = df_test.iloc[i]['C']
        signal = df_test.iloc[i]['Signal']
        sma_200 = df_test.iloc[i]['SMA_200']
        
        # Trend Filter: Only Buy if Price > SMA 200
        is_uptrend = price > sma_200
        
        if signal == 1 and position == 0 and is_uptrend:
            # Buy
            position = cash / price
            cash = 0
        elif (signal == -1 or not is_uptrend) and position > 0:
            # Sell (Signal Sell OR Trend broken)
            cash = position * price
            position = 0
            
        # Value
        val = cash + (position * price)
        portfolio_values.append(val)
        
    df_test['Portfolio_Value'] = portfolio_values
    return df_test

def main():
    # Load
    try:
        df = load_data('data/SUNPHARMA_nifty50.csv')
    except FileNotFoundError:
        print("Error: File not found. Please check the path.")
        return

    # Features
    df = add_features(df)
    
    # Labels
    df = create_labels(df, threshold=0.02) # 2% threshold for 5-day return
    
    # Drop NaN
    df.dropna(inplace=True)
    
    # Feature Columns
    exclude_cols = ['Target', 'Future_Ret', 'O', 'H', 'L', 'C', 'V', 'VWAP', 'Date']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    print(f"Features used: {feature_cols}")
    
    # Split
    train_mask = (df.index >= '2002-01-01') & (df.index <= '2016-12-31')
    test_mask = ((df.index >= '2017-01-01') & (df.index <= '2019-12-31')) | \
                ((df.index >= '2022-01-01') & (df.index <= '2025-12-31'))
                
    X_train = df.loc[train_mask, feature_cols]
    y_train = df.loc[train_mask, 'Target']
    
    X_test = df.loc[test_mask, feature_cols]
    y_test = df.loc[test_mask, 'Target']
    df_test = df.loc[test_mask]
    
    print(f"Train Size: {len(X_train)}")
    print(f"Test Size: {len(X_test)}")
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("Error: Empty train or test set.")
        return

    # Train with Grid Search
    print("Tuning Random Forest...")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'min_samples_leaf': [1, 5]
    }
    
    tscv = TimeSeriesSplit(n_splits=3)
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=tscv, scoring='precision_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_clf = grid_search.best_estimator_
    print(f"Best Params: {grid_search.best_params_}")
    
    # Feature Selection
    print("Selecting best features...")
    selector = SelectFromModel(best_clf, threshold='mean', prefit=True)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    # Retrain on selected features (optional, but good for robustness)
    # Actually, best_clf is already trained on all features. Let's stick to it or retrain.
    # Let's just use the best_clf as is for simplicity, or retrain on selected features.
    # Retraining on selected features:
    best_clf.fit(X_train_selected, y_train)
    
    # Evaluate
    y_pred = best_clf.predict(X_test_selected)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Backtest
    # Note: We need to pass a wrapper or handle the feature selection in backtest
    # We'll just manually predict in backtest function if we passed the model, 
    # but here we can just pass the predictions to a modified backtest or 
    # pass the selected X_test to the model.
    
    # Let's modify backtest to accept predictions directly to avoid confusion
    def backtest_with_preds(predictions, df_test, initial_capital=100000):
        print("Running backtest...")
        df_test = df_test.copy()
        df_test['Signal'] = predictions
        
        cash = initial_capital
        position = 0 
        portfolio_values = []
        
        for i in range(len(df_test)):
            price = df_test.iloc[i]['C']
            signal = df_test.iloc[i]['Signal']
            sma_200 = df_test.iloc[i]['SMA_200']
            
            # Trend Filter: Only Buy if Price > SMA 200
            is_uptrend = price > sma_200
            
            if signal == 1 and position == 0 and is_uptrend:
                # Buy
                position = cash / price
                cash = 0
            elif (signal == -1 or not is_uptrend) and position > 0:
                # Sell (Signal Sell OR Trend broken)
                cash = position * price
                position = 0
                
            # Value
            val = cash + (position * price)
            portfolio_values.append(val)
            
        df_test['Portfolio_Value'] = portfolio_values
        return df_test

    results = backtest_with_preds(y_pred, df_test)
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(results.index, results['Portfolio_Value'], label='Strategy')
    
    # Benchmark
    initial_price = df_test.iloc[0]['C']
    initial_capital = 100000
    shares = initial_capital / initial_price
    results['Benchmark'] = results['C'] * shares
    plt.plot(results.index, results['Benchmark'], label='Buy & Hold', linestyle='--')
    
    plt.title('Optimized Strategy vs Benchmark (SUNPHARMA)')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value')
    plt.legend()
    plt.grid(True)
    plt.savefig('backtest_result_optimized.png')
    print("Backtest plot saved to backtest_result_optimized.png")
    
    # Final Stats
    final_val = results['Portfolio_Value'].iloc[-1]
    bench_val = results['Benchmark'].iloc[-1]
    print(f"Final Strategy Value: {final_val:.2f}")
    print(f"Final Benchmark Value: {bench_val:.2f}")
    
    # Save results
    results[['C', 'Signal', 'Portfolio_Value', 'Benchmark']].to_csv('backtest_results_optimized.csv')

if __name__ == "__main__":
    main()
