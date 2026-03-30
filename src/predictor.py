"""
ES Futures Prediction Engine
=============================
Loads trained XGBoost models, fetches live data from yfinance,
builds features, and produces predictions.

All price moves are displayed in TICKS (1 tick = 0.25 points for ES).
"""

import xgboost as xgb
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
import json
import os

from src.features import build_all_features, FEATURE_COLS, points_to_ticks


class ESPredictor:
    """Live ES futures predictor using XGBoost."""

    TICKER = "ES=F"
    TICK_SIZE = 0.25  # ES tick size in points
    TICKS_PER_POINT = 4
    EASTERN = pytz.timezone('US/Eastern')
    LABEL_NAMES = {0: 'DOWN', 1: 'FLAT', 2: 'UP'}
    LABEL_COLORS = {0: '#FF4444', 1: '#888888', 2: '#00CC66'}
    LABEL_ARROWS = {0: '▼', 1: '▸', 2: '▲'}

    def __init__(self, model_dir="models"):
        """Load the trained models and metadata."""
        self.model_dir = model_dir
        self.clf_model = None
        self.reg_model = None
        self.metadata = None
        self.last_data = None
        self.last_prediction = None

        self._load_models()

    def _load_models(self):
        """Load classifier, regressor, and metadata from disk."""
        # Try v2 (RVD-enhanced) first, fall back to v1
        clf_path = os.path.join(self.model_dir, "es_direction_classifier_v2_rvd.json")
        if not os.path.exists(clf_path):
            clf_path = os.path.join(self.model_dir, "es_direction_classifier.json")

        reg_path = os.path.join(self.model_dir, "es_magnitude_regressor_v2_rvd.json")
        if not os.path.exists(reg_path):
            reg_path = os.path.join(self.model_dir, "es_magnitude_regressor.json")

        meta_path = os.path.join(self.model_dir, "model_metadata_v2.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(self.model_dir, "model_metadata.json")

        self.clf_model = xgb.Booster()
        self.clf_model.load_model(clf_path)

        self.reg_model = xgb.Booster()
        self.reg_model.load_model(reg_path)

        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self.metadata = json.load(f)

    def fetch_live_data(self, lookback_days=5):
        """
        Fetch recent 1-minute ES data from yfinance.
        We need enough history for rolling calculations to warm up.
        """
        try:
            ticker = yf.Ticker(self.TICKER)

            # yfinance allows max 7 days of 1-minute data
            # We fetch 5 days to ensure enough bars for 60-period rolling features
            data = ticker.history(period=f"{lookback_days}d", interval="1m")

            if data.empty:
                return None

            # Standardize column names to match training data
            data.columns = [c.lower() for c in data.columns]

            # Keep only OHLCV
            data = data[['open', 'high', 'low', 'close', 'volume']].copy()

            # Ensure timezone is US/Eastern
            if data.index.tz is None:
                data.index = data.index.tz_localize('UTC').tz_convert(self.EASTERN)
            elif str(data.index.tz) != 'US/Eastern':
                data.index = data.index.tz_convert(self.EASTERN)

            data.index.name = 'timestamp'

            # Remove zero-volume bars (market closed)
            data = data[data['volume'] > 0]

            # Sort chronologically
            data = data.sort_index()

            self.last_data = data
            return data

        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    def predict(self, data=None):
        """
        Run prediction on the latest available data.

        Returns a dict with:
        - direction: 'UP', 'DOWN', or 'FLAT'
        - direction_code: 2, 0, or 1
        - confidence: 0.0 to 1.0
        - magnitude_ticks: predicted move in ticks
        - magnitude_points: predicted move in points
        - probabilities: {DOWN: x, FLAT: y, UP: z}
        - current_price: latest close
        - rvd_state: current RVD state
        - arrow: direction arrow character
        - color: direction color hex
        - timestamp: prediction time
        """
        if data is None:
            data = self.fetch_live_data()

        if data is None or len(data) < 120:
            return self._empty_prediction("Insufficient data")

        try:
            # Build features
            featured = build_all_features(data)

            # Get the last row (most recent bar)
            latest = featured.iloc[[-1]]

            # Check for missing features
            missing = [c for c in FEATURE_COLS if c not in latest.columns]
            if missing:
                return self._empty_prediction(f"Missing features: {missing[:5]}")

            # Check for NaN in features
            feature_row = latest[FEATURE_COLS]
            if feature_row.isnull().any().any():
                # Try the second-to-last row
                if len(featured) > 1:
                    latest = featured.iloc[[-2]]
                    feature_row = latest[FEATURE_COLS]
                if feature_row.isnull().any().any():
                    return self._empty_prediction("Features contain NaN (warmup)")

            # Create DMatrix for XGBoost
            dmatrix = xgb.DMatrix(feature_row)

            # Classifier prediction
            probs = self.clf_model.predict(dmatrix)[0]
            direction_code = int(np.argmax(probs))
            confidence = float(np.max(probs))

            # Regressor prediction (magnitude in points)
            magnitude_points = float(self.reg_model.predict(dmatrix)[0])
            magnitude_ticks = points_to_ticks(abs(magnitude_points))

            # Apply direction sign to magnitude
            if direction_code == 0:  # DOWN
                magnitude_ticks = -abs(magnitude_ticks)
            elif direction_code == 2:  # UP
                magnitude_ticks = abs(magnitude_ticks)
            else:  # FLAT
                magnitude_ticks = round(points_to_ticks(magnitude_points), 1)

            # Current price and RVD info
            current_price = float(data['close'].iloc[-1])

            # Get current RVD state from the featured data
            # We need to re-classify since we dropped rvd_state in cleanup
            if len(data) >= 2:
                curr = data.iloc[-1]
                prev = data.iloc[-2]
                rvd = self._get_rvd_state(curr, prev)
            else:
                rvd = "N/A"

            prediction = {
                'direction': self.LABEL_NAMES[direction_code],
                'direction_code': direction_code,
                'confidence': confidence,
                'magnitude_ticks': round(magnitude_ticks, 1),
                'magnitude_points': round(magnitude_points, 4),
                'probabilities': {
                    'DOWN': round(float(probs[0]), 4),
                    'FLAT': round(float(probs[1]), 4),
                    'UP': round(float(probs[2]), 4),
                },
                'current_price': current_price,
                'rvd_state': rvd,
                'arrow': self.LABEL_ARROWS[direction_code],
                'color': self.LABEL_COLORS[direction_code],
                'timestamp': datetime.now(self.EASTERN).strftime('%H:%M:%S ET'),
                'data_timestamp': str(data.index[-1]),
                'status': 'ok',
            }

            self.last_prediction = prediction
            return prediction

        except Exception as e:
            return self._empty_prediction(f"Prediction error: {str(e)}")

    def _get_rvd_state(self, curr, prev):
        """Classify a single bar's RVD state."""
        c, h, l = curr['close'], curr['high'], curr['low']
        ph, pl = prev['high'], prev['low']

        if (c > ph or c < pl) and (h > ph and l < pl):
            return 'D_x'
        if (c > ph) and (l >= pl):
            return 'D_up'
        if (c < pl) and (h <= ph):
            return 'D_down'
        if (h <= ph) and (l >= pl):
            return 'R'
        if (h > ph) and (l < pl) and (c <= ph) and (c >= pl):
            return 'V_x'
        if (h > ph) and (l >= pl) and (c <= ph):
            return 'V_up'
        if (l < pl) and (h <= ph) and (c >= pl):
            return 'V_down'
        return 'R'

    def _empty_prediction(self, reason="No data"):
        """Return a placeholder prediction when data isn't available."""
        return {
            'direction': 'N/A',
            'direction_code': 1,
            'confidence': 0.0,
            'magnitude_ticks': 0,
            'magnitude_points': 0,
            'probabilities': {'DOWN': 0.333, 'FLAT': 0.334, 'UP': 0.333},
            'current_price': 0,
            'rvd_state': 'N/A',
            'arrow': '?',
            'color': '#888888',
            'timestamp': datetime.now(self.EASTERN).strftime('%H:%M:%S ET'),
            'data_timestamp': 'N/A',
            'status': reason,
        }

    def get_price_history(self, data=None, n_bars=60):
        """Get recent price history for charting."""
        if data is None:
            data = self.last_data
        if data is None:
            return pd.DataFrame()
        return data.tail(n_bars)[['open', 'high', 'low', 'close', 'volume']].copy()
