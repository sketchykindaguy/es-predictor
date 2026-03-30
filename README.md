# ES Futures 5-Minute Price Predictor

A real-time E-mini S&P 500 (ES) futures price prediction app powered by XGBoost and 17 years of historical data.

## What It Does
- Streams live ES futures prices via yfinance (delayed data)
- Predicts the next 5-minute price direction (up/down/flat) and estimated magnitude
- Displays predictions with confidence levels on a clean dashboard

## Architecture
- **Training**: XGBoost model trained on 17 years of 1-minute OHLCV bars (runs on NVIDIA DGX Spark)
- **Inference**: Lightweight prediction engine using saved model
- **Frontend**: Streamlit dashboard with live charts and prediction display
- **Data Feed**: yfinance free delayed data (ES=F)

## Project Structure
```
es_predictor/
├── .streamlit/config.toml    # Streamlit theme & settings
├── notebooks/
│   └── 01_train_model.ipynb  # Training notebook (run on DGX Spark)
├── models/                   # Saved trained models
├── src/
│   ├── features.py           # Feature engineering pipeline
│   └── predictor.py          # Prediction engine
├── app.py                    # Streamlit dashboard
├── requirements.txt          # Python dependencies
└── README.md
```

## Setup
1. Train the model using the notebook on your DGX Spark
2. Push the trained model to this repo
3. Deploy to Streamlit Community Cloud
4. Share the URL with your crew

## Disclaimer
This tool is for educational and informational purposes only. It is not financial advice. 
Past performance does not guarantee future results. Trade at your own risk.
