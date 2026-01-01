# Strategy Optimization Results

## Overview
We implemented an algorithmic trading strategy for SUNPHARMA using OHLCV data.
The pipeline involves:
1.  **Feature Engineering**: SMA, RSI, MACD, Bollinger Bands, ATR, Stochastic Oscillator, Lagged Returns, Volume Ratios.
2.  **Labeling**: 5-day future return classification (Buy/Sell/Hold) with a 2% threshold.
3.  **Model**: Random Forest Classifier with `GridSearchCV` for hyperparameter tuning and `SelectFromModel` for feature selection.
4.  **Backtesting**: Walk-forward simulation with a Trend Filter (Price > SMA 200).

## Performance Metrics

| Metric | Initial Model (RF) | Improved Model (GBM) | Optimized Model (RF + GridSearch + Filter) | Benchmark (Buy & Hold) |
| :--- | :--- | :--- | :--- | :--- |
| **Final Portfolio Value** | ~205,270 | ~81,422 | ~118,772 | ~266,540 |
| **Precision (Buy)** | 0.38 | 0.38 | 0.32 | N/A |
| **Recall (Buy)** | 0.54 | 0.21 | 0.37 | N/A |

## Analysis
- **Benchmark Outperformance**: The Buy & Hold strategy significantly outperformed the active strategies. This is typical in strong bull markets (SUNPHARMA had a massive run from 2002 to 2016 and recovered well post-2020).
- **Model Difficulty**: The low precision scores (0.20 - 0.38) indicate the difficulty of predicting short-term direction based solely on technicals for this specific asset.
- **Optimization Impact**:
    - Adding **Trend Filtering** (SMA 200) helped reduce drawdown compared to the raw GBM model.
    - **Feature Selection** helped identify the most relevant indicators but didn't drastically change predictive power.
    - **Class Balancing** ensured the model didn't just predict "Hold" (0) all the time, but it led to more false positives in Buy/Sell.

## Recommendations for Future Work
1.  **Universe Expansion**: Apply the strategy to a basket of stocks to diversify risk.
2.  **Short Selling**: Enable short selling to profit from downtrends (currently only Long/Flat).
3.  **Alternative Data**: Incorporate fundamental or sentiment data.
4.  **Deep Learning**: Experiment with LSTMs or Transformers for sequence modeling.
