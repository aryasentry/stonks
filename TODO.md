# Stock Trading Strategy with Ensemble Classifier

## 1. Data Exploration and Preparation
- [x] **Load Data**: Read OHLCV data from the `data` folder.
- [x] **Data Cleaning**: Handle missing values and adjust for splits/dividends if necessary (assuming raw OHLCV).
- [x] **Exploratory Data Analysis (EDA)**: Visualize price history and volume.

## 2. Feature Engineering
- [x] **Technical Indicators**: Compute features like:
    - Moving Averages (SMA/EMA: 10, 50, 200 days)
    - RSI (Relative Strength Index)
    - MACD (Moving Average Convergence Divergence)
    - Bollinger Bands
    - Momentum/Rate of Change
    - Volume-based indicators (e.g., OBV)
- [x] **Lagged Returns**: Add lagged log-returns.

## 3. Label Generation
- [x] **Define Targets**: Create Buy/Hold/Sell signals based on future returns (e.g., next 1-5 days).
    - Buy: Return > Threshold
    - Sell: Return < -Threshold
    - Hold: Otherwise

## 4. Model Training
- [x] **Split Data**:
    - **Train**: 2002 - 2016
    - **Test**: 2017 - 2025 (Excluding 2020-2021)
- [x] **Model Selection**: Use an Ensemble Classifier (e.g., Random Forest).
- [x] **Training**: Train the model on the training set.

## 5. Backtesting and Simulation
- [x] **Simulation Logic**:
    - Start with initial capital.
    - Execute trades based on model signals (+1 Buy, -1 Sell, 0 Hold).
    - Track portfolio value over time.
- [x] **Performance Evaluation**:
    - Calculate total return, annualized return, Sharpe ratio, max drawdown.
    - Compare against a Buy-and-Hold benchmark.
- [x] **Visualization**: Plot Equity Curve vs. Benchmark.

## 6. Reporting
- [x] **Summary**: Document findings and model performance.
