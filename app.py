import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.feature_selection import SelectFromModel
import plotly.graph_objects as go

# Set page config
st.set_page_config(page_title="Quant Stock Strategy", layout="wide")

# --- Helper Functions (Adapted from strategy.py) ---

@st.cache_data
def load_data(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y %H:%M:%S')
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)
    return df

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

def compute_stochastic(df, k_period=14, d_period=3):
    low_min = df['L'].rolling(window=k_period).min()
    high_max = df['H'].rolling(window=k_period).max()
    k = 100 * ((df['C'] - low_min) / (high_max - low_min))
    d = k.rolling(window=d_period).mean()
    return k, d

def add_features(df):
    df = df.copy()
    # Moving Averages
    df['SMA_10'] = df['C'].rolling(window=10).mean()
    df['SMA_50'] = df['C'].rolling(window=50).mean()
    df['SMA_200'] = df['C'].rolling(window=200).mean()
    
    # Distance from SMA (New Feature)
    df['Dist_SMA_200'] = (df['C'] - df['SMA_200']) / df['SMA_200']
    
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
    
    # Stochastic
    df['Stoch_K'], df['Stoch_D'] = compute_stochastic(df)
    
    # Lagged Returns
    df['Log_Ret'] = np.log(df['C'] / df['C'].shift(1))
    for lag in [1, 2, 3, 5]:
        df[f'Log_Ret_Lag_{lag}'] = df['Log_Ret'].shift(lag)
        
    # Volume Change
    df['Vol_Change'] = df['V'].pct_change()
    df['Vol_MA_20'] = df['V'].rolling(window=20).mean()
    df['Vol_Ratio'] = df['V'] / df['Vol_MA_20']
    
    return df

def create_labels(df, threshold=0.0): 
    # Future return (next 5 days)
    # Target: Simply predict if price will be higher in a week (Trend Following)
    df['Future_Ret'] = df['C'].shift(-5) / df['C'] - 1
    
    # Binary Classification: 1 if Up, 0 if Down
    df['Target'] = (df['Future_Ret'] > threshold).astype(int)
    return df

def backtest_with_preds(predictions, df_test, initial_capital=100000):
    df_test = df_test.copy()
    df_test['Signal'] = predictions
    
    cash = initial_capital
    position = 0 
    portfolio_values = []
    
    # Trailing Stop Variables
    highest_price = 0
    trailing_stop_pct = 0.10 # 10% Trailing Stop
    
    for i in range(len(df_test)):
        price = df_test.iloc[i]['C']
        signal = df_test.iloc[i]['Signal']
        sma_200 = df_test.iloc[i]['SMA_200']
        
        # Trend Filter: Long Term Trend
        is_uptrend = price > sma_200
        
        # Update Trailing Stop
        if position > 0:
            if price > highest_price:
                highest_price = price
            
            # Stop Loss Condition
            stop_price = highest_price * (1 - trailing_stop_pct)
            if price < stop_price:
                # STOP LOSS HIT - SELL
                cash = position * price
                position = 0
                highest_price = 0
        
        # BUY LOGIC: 
        # 1. Long Term Trend is UP (Price > SMA 200)
        # 2. AI predicts short-term UP (Signal 1)
        if signal == 1 and position == 0 and is_uptrend:
            position = cash / price
            cash = 0
            highest_price = price # Initialize trailing stop
            
        # SELL LOGIC: Trend Broken (Price < SMA 200)
        # We hold as long as the trend is intact and trailing stop isn't hit
        elif position > 0 and not is_uptrend:
            cash = position * price
            position = 0
            highest_price = 0
            
        # Value
        val = cash + (position * price)
        portfolio_values.append(val)
        
    df_test['Portfolio_Value'] = portfolio_values
    df_test['Position'] = df_test['Portfolio_Value'] / df_test['C'] # Approx shares
    # Identify trade points: where position changes
    df_test['Trade'] = df_test['Position'].diff()
    return df_test

# --- Main App Layout ---

st.title("📈 AI Stock Trading Strategy")
st.markdown("""
This application simulates an algorithmic trading strategy using **Machine Learning (Random Forest)**.
**Strategy**: Trend Following (SMA 200) + AI Momentum Filter.
""")

# Sidebar for inputs
st.sidebar.header("Configuration")

# Data Selection
data_dir = "data"
if os.path.exists(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    selected_file = st.sidebar.selectbox("Select Stock Data", files)
else:
    st.error("Data directory not found!")
    selected_file = None

initial_capital = st.sidebar.number_input("Initial Capital (₹)", value=100000, step=10000, min_value=0)
threshold_pct = st.sidebar.slider("Target Return Threshold (%)", 0.0, 2.0, 0.0, 0.1)

# Tabs
tab1, tab2 = st.tabs(["📊 Backtest Simulation", "🔍 Signal Checker"])

if selected_file:
    filepath = os.path.join(data_dir, selected_file)
    
    # Load and process data once for both tabs
    with st.spinner("Loading and processing data..."):
        df = load_data(filepath)
        df = add_features(df)
        df = create_labels(df, threshold=threshold_pct/100)
        df.dropna(inplace=True)
        
        # Split Data
        exclude_cols = ['Target', 'Future_Ret', 'O', 'H', 'L', 'C', 'V', 'VWAP', 'Date']
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # Dynamic Split based on available data
        min_date = df.index.min()
        max_date = df.index.max()
        
        st.write(f"**Data Range**: {min_date.date()} to {max_date.date()}")
        
        # Use 70% for train, 30% for test (simple chronological split)
        split_idx = int(len(df) * 0.7)
        split_date = df.index[split_idx]
        
        train_mask = (df.index < split_date)
        test_mask = (df.index >= split_date)
        
        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, 'Target']
        X_test = df.loc[test_mask, feature_cols]
        y_test = df.loc[test_mask, 'Target']
        df_test = df.loc[test_mask]
        
        st.write(f"**Training**: {len(X_train)} days (until {split_date.date()})")
        st.write(f"**Testing**: {len(X_test)} days (from {split_date.date()})")

        # Data Preview
        st.subheader("Data Preview")
        # Show first 5 and last 5 rows with an ellipsis separator
        head = df.head(5)
        tail = df.tail(5)
        
        # Create a separator row
        separator = pd.DataFrame([['...'] * len(df.columns)], columns=df.columns, index=[0])
        
        # Concatenate for display
        # We need to ensure types match for display, so convert to string for this view
        preview_df = pd.concat([head.astype(str), separator, tail.astype(str)])
        st.dataframe(preview_df)

    # --- Tab 1: Backtest Simulation ---
    with tab1:
        if st.button("Run Simulation", key="sim_btn"):
            if len(X_train) == 0 or len(X_test) == 0:
                st.error("Insufficient data for training or testing.")
                st.stop()

            with st.spinner("Training Model..."):
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Random Forest Classifier
                # Standard configuration for robust prediction
                rf = RandomForestClassifier(
                    n_estimators=200, 
                    max_depth=10,
                    random_state=42
                )
                rf.fit(X_train_scaled, y_train)
                y_pred = rf.predict(X_test_scaled)
                
                # Metrics
                st.subheader("Model Performance")
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                report_df.rename(index={'0': 'Down/Flat (0)', '1': 'Up (1)'}, inplace=True)
                st.dataframe(report_df)
                
            with st.spinner("Running Backtest..."):
                results = backtest_with_preds(y_pred, df_test, initial_capital)
                
                # Benchmark
                initial_price = df_test.iloc[0]['C']
                shares = initial_capital / initial_price
                results['Benchmark'] = results['C'] * shares
                
                # Final Metrics
                final_strategy = results['Portfolio_Value'].iloc[-1]
                final_benchmark = results['Benchmark'].iloc[-1]
                strategy_ret = (final_strategy - initial_capital) / initial_capital * 100
                benchmark_ret = (final_benchmark - initial_capital) / initial_capital * 100
                
                col1, col2 = st.columns(2)
                col1.metric("Strategy Final Value", f"₹{final_strategy:,.2f}", f"{strategy_ret:.2f}%")
                col2.metric("Benchmark Final Value", f"₹{final_benchmark:,.2f}", f"{benchmark_ret:.2f}%")
                
                # Plot Equity Curve
                st.subheader("Equity Curve")
                st.line_chart(results[['Portfolio_Value', 'Benchmark']])

                # Plot Signals on Price Chart
                st.subheader("Price History & Trade Signals")
                
                fig = go.Figure()

                # Price Line
                fig.add_trace(go.Scatter(
                    x=results.index, 
                    y=results['C'], 
                    mode='lines', 
                    name='Close Price',
                    line=dict(color='blue', width=1)
                ))

                # Buy Markers
                buys = results[results['Trade'] > 0]
                fig.add_trace(go.Scatter(
                    x=buys.index, 
                    y=buys['C'], 
                    mode='markers', 
                    name='Buy Signal',
                    marker=dict(symbol='triangle-up', size=12, color='green', line=dict(width=1, color='black'))
                ))

                # Sell Markers
                sells = results[results['Trade'] < 0]
                fig.add_trace(go.Scatter(
                    x=sells.index, 
                    y=sells['C'], 
                    mode='markers', 
                    name='Sell Signal',
                    marker=dict(symbol='triangle-down', size=12, color='red', line=dict(width=1, color='black'))
                ))
                
                # Hold Markers
                holds = results[results['Signal'] == 0]
                fig.add_trace(go.Scatter(
                    x=holds.index,
                    y=holds['C'],
                    mode='markers',
                    name='Wait/Hold',
                    marker=dict(symbol='circle', size=4, color='gray', opacity=0.5),
                    visible='legendonly'
                ))

                fig.update_layout(
                    title=f"Buy/Sell Signals for {selected_file}",
                    xaxis_title="Date",
                    yaxis_title="Price (₹)",
                    height=600,
                    dragmode='zoom',
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

                # Trade Log
                st.subheader("Recent Trade Log")
                trades = results[results['Trade'] != 0].copy()
                trades['Action'] = trades['Trade'].apply(lambda x: 'BUY' if x > 0 else 'SELL')
                trades = trades[['C', 'Action', 'Portfolio_Value']]
                trades.columns = ['Price', 'Action', 'Portfolio Value']
                st.dataframe(trades.tail(10).sort_index(ascending=False))
                
                # Download Results
                csv = results.to_csv().encode('utf-8')
                st.download_button(
                    label="Download Backtest Data",
                    data=csv,
                    file_name='backtest_results.csv',
                    mime='text/csv',
                )

    # --- Tab 2: Signal Checker ---
    with tab2:
        st.header("🔍 Check Signal for a Specific Date")
        
        # Date Input
        min_date = df_test.index.min().date()
        max_date = df_test.index.max().date()
        
        check_date = st.date_input("Select Date", value=max_date, min_value=min_date, max_value=max_date)
        
        if st.button("Check Signal"):
            # Convert to datetime
            check_dt = pd.to_datetime(check_date)
            
            if check_dt in df_test.index:
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                
                # Train model
                rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
                rf.fit(X_train_scaled, y_train)
                
                # Get row features
                row = df.loc[[check_dt], feature_cols]
                row_scaled = scaler.transform(row)
                
                # Predict
                prediction = rf.predict(row_scaled)[0]
                prob = rf.predict_proba(row_scaled)[0][1]
                
                # Get Trend info
                price = df.loc[check_dt, 'C']
                sma_200 = df.loc[check_dt, 'SMA_200']
                is_uptrend = price > sma_200
                
                # Determine Action
                action = "WAIT"
                reason = f"Model predicts Down/Flat (0) - Confidence {prob:.2f}"
                color = "gray"
                
                if prediction == 1:
                    if is_uptrend:
                        action = "BUY"
                        reason = f"Model predicts Up (1) AND Price > SMA 200 (Uptrend)"
                        color = "green"
                    else:
                        action = "WAIT (Filtered)"
                        reason = f"Model predicts Up (1) BUT Price < SMA 200 (Downtrend)"
                        color = "orange"
                
                # Check for Sell condition
                if not is_uptrend:
                    technical_status = "Downtrend (SMA 200)"
                    tech_color = "red"
                else:
                    technical_status = "Uptrend (SMA 200)"
                    tech_color = "green"
                
                st.markdown(f"### Signal: :{color}[{action}]")
                st.markdown(f"**Technical Status**: :{tech_color}[{technical_status}]")
                st.write(f"**Reason:** {reason}")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Close Price", f"₹{price:,.2f}")
                col2.metric("200-Day SMA", f"₹{sma_200:,.2f}")
                col3.metric("AI Buy Prob", f"{prob*100:.1f}%")
                
            else:
                st.error("Data not available for this date (it might be a holiday or outside the test range).")

else:
    st.warning("Please select a file to start.")
