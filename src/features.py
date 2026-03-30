"""
Feature Engineering Pipeline for Live Prediction
=================================================
Builds the same 108 features used during training,
including RVD states, string IDs, and wick gaps.

Maintains a rolling buffer of recent bars so all
rolling calculations work correctly on live data.
"""

import pandas as pd
import numpy as np


# Must match training exactly
FEATURE_COLS = [
    # Momentum
    'roc_5', 'roc_10', 'roc_20', 'roc_60',
    'ema_9_slope', 'price_vs_ema_9',
    'ema_21_slope', 'price_vs_ema_21',
    'ema_50_slope', 'price_vs_ema_50',
    'rsi_14', 'rsi_7',
    'macd', 'macd_signal', 'macd_histogram',
    'bar_direction', 'consecutive_bars',

    # Volatility
    'bar_range', 'bar_range_avg_20', 'bar_range_ratio',
    'atr_14', 'atr_50', 'atr_ratio',
    'bb_width', 'bb_position',
    'return_std_20', 'return_std_60',

    # Volume
    'vol_sma_20', 'vol_sma_60', 'vol_spike',
    'price_vs_vwap', 'vol_momentum', 'vol_momentum_ma_20',
    'buy_pressure', 'buy_pressure_ma_10',
    'obv_slope_20',

    # Market structure
    'is_rth', 'dist_session_high', 'dist_session_low',
    'session_range', 'session_position', 'bars_in_session',

    # Time
    'hour', 'minute', 'day_of_week',
    'time_sin', 'time_cos', 'dow_sin', 'dow_cos',

    # Multi-timeframe
    'volume_5m', 'range_5m', 'volume_15m', 'range_15m',
    'range_60m', 'return_5m', 'return_15m', 'return_60m',

    # RVD Core
    'rvd_ordinal', 'is_anchor', 'anchor_direction', 'violation_direction',

    # RVD One-hot
    'rvd_D_up', 'rvd_D_down', 'rvd_D_x', 'rvd_R',
    'rvd_V_up', 'rvd_V_down', 'rvd_V_x',

    # RVD Rolling
    'rvd_momentum_10', 'rvd_momentum_20',
    'anchor_freq_20', 'anchor_freq_60', 'violation_freq_20',
    'bars_since_anchor', 'last_anchor_direction',

    # String ID
    'string_length', 'ticks_in_string',
    'string_count_R', 'string_count_V_up', 'string_count_V_down', 'string_count_V_x',
    'string_violation_ratio', 'string_respect_ratio', 'string_v_bias',
    'prev_string_len', 'prev_string_violation_ratio', 'prev_string_respect_ratio',

    # Wick
    'upper_wick_size', 'lower_wick_size', 'body_size',
    'upper_wick_ratio', 'lower_wick_ratio', 'total_wick_ratio',

    # Wick gaps
    'bullish_wick_gap', 'bullish_gap_size',
    'bearish_wick_gap', 'bearish_gap_size',
    'dist_to_bull_gap', 'dist_to_bear_gap',
    'in_bull_gap', 'in_bear_gap',

    # MTF RVD
    'rvd_5m_ordinal', 'rvd_5m_is_anchor',
    'rvd_15m_ordinal', 'rvd_15m_is_anchor',
    'rvd_60m_ordinal', 'rvd_60m_is_anchor',
    'rvd_mtf_alignment',
]

# Ticks per point for ES futures
ES_TICKS_PER_POINT = 4  # 1 point = 4 ticks (0.25 per tick)


def points_to_ticks(points):
    """Convert ES points to ticks."""
    return points * ES_TICKS_PER_POINT


def ticks_to_points(ticks):
    """Convert ticks to ES points."""
    return ticks / ES_TICKS_PER_POINT


def calc_rsi(series, period=14):
    """Calculate RSI."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def classify_rvd_vectorized(df):
    """Classify all bars into 7 RVD types using vectorized operations."""
    c = df['close'].values
    h = df['high'].values
    l = df['low'].values
    ph = df['high'].shift(1).values
    pl = df['low'].shift(1).values

    cond_dx = ((c > ph) | (c < pl)) & (h > ph) & (l < pl)
    cond_dup = (c > ph) & (l >= pl) & ~cond_dx
    cond_ddown = (c < pl) & (h <= ph) & ~cond_dx
    cond_r = (h <= ph) & (l >= pl)
    cond_vx = (h > ph) & (l < pl) & (c <= ph) & (c >= pl)
    cond_vup = (h > ph) & (l >= pl) & (c <= ph) & ~cond_dup
    cond_vdown = (l < pl) & (h <= ph) & (c >= pl) & ~cond_ddown

    conditions = [cond_dx, cond_dup, cond_ddown, cond_r, cond_vx, cond_vup, cond_vdown]
    choices = ['D_x', 'D_up', 'D_down', 'R', 'V_x', 'V_up', 'V_down']

    df['rvd_state'] = np.select(conditions, choices, default='R')
    return df


def compute_mtf_rvd(df, period, label):
    """Compute RVD state on a higher timeframe using rolling aggregation."""
    mtf_high = df['high'].rolling(period).max()
    mtf_low = df['low'].rolling(period).min()
    mtf_close = df['close']

    mtf_prev_high = df['high'].shift(period).rolling(period).max()
    mtf_prev_low = df['low'].shift(period).rolling(period).min()

    c = mtf_close.values
    h = mtf_high.values
    l = mtf_low.values
    ph = mtf_prev_high.values
    pl = mtf_prev_low.values

    cond_dx = ((c > ph) | (c < pl)) & (h > ph) & (l < pl)
    cond_dup = (c > ph) & (l >= pl) & ~cond_dx
    cond_ddown = (c < pl) & (h <= ph) & ~cond_dx
    cond_r = (h <= ph) & (l >= pl)
    cond_vx = (h > ph) & (l < pl) & (c <= ph) & (c >= pl)
    cond_vup = (h > ph) & (l >= pl) & (c <= ph) & ~cond_dup
    cond_vdown = (l < pl) & (h <= ph) & (c >= pl) & ~cond_ddown

    conditions = [cond_dx, cond_dup, cond_ddown, cond_r, cond_vx, cond_vup, cond_vdown]
    choices_ord = [-1, 3, -3, 0, 0, 2, -2]
    choices_anchor = [1, 1, 1, 0, 0, 0, 0]

    df[f'rvd_{label}_ordinal'] = np.select(conditions, choices_ord, default=0)
    df[f'rvd_{label}_is_anchor'] = np.select(conditions, choices_anchor, default=0)
    return df


def build_all_features(df):
    """
    Build all 108 features from OHLCV 1-minute bars.

    Input: DataFrame with DatetimeIndex (US/Eastern), columns: open, high, low, close, volume
    Needs at least 120 rows for rolling calculations to warm up.

    Returns: DataFrame with all feature columns added.
    """
    df = df.copy()

    # ========================
    # MOMENTUM
    # ========================
    for period in [5, 10, 20, 60]:
        df[f'roc_{period}'] = df['close'] - df['close'].shift(period)

    for period in [9, 21, 50]:
        ema = df['close'].ewm(span=period, adjust=False).mean()
        df[f'ema_{period}_slope'] = ema - ema.shift(5)
        df[f'price_vs_ema_{period}'] = df['close'] - ema

    df['rsi_14'] = calc_rsi(df['close'], 14)
    df['rsi_7'] = calc_rsi(df['close'], 7)

    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_histogram'] = df['macd'] - df['macd_signal']

    df['bar_direction'] = np.sign(df['close'] - df['open'])
    groups = (df['bar_direction'] != df['bar_direction'].shift()).cumsum()
    df['consecutive_bars'] = df.groupby(groups).cumcount() + 1
    df['consecutive_bars'] = df['consecutive_bars'] * df['bar_direction']

    # ========================
    # VOLATILITY
    # ========================
    df['bar_range'] = df['high'] - df['low']
    df['bar_range_avg_20'] = df['bar_range'].rolling(20).mean()
    df['bar_range_ratio'] = df['bar_range'] / df['bar_range_avg_20'].replace(0, np.nan)

    high_low = df['high'] - df['low']
    high_close_prev = (df['high'] - df['close'].shift(1)).abs()
    low_close_prev = (df['low'] - df['close'].shift(1)).abs()
    true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    df['atr_14'] = true_range.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    df['atr_50'] = true_range.ewm(alpha=1/50, min_periods=50, adjust=False).mean()
    df['atr_ratio'] = df['atr_14'] / df['atr_50']

    bb_sma = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    bb_upper = bb_sma + 2 * bb_std
    bb_lower = bb_sma - 2 * bb_std
    df['bb_width'] = (bb_upper - bb_lower) / bb_sma
    df['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    returns_1m = df['close'].pct_change()
    df['return_std_20'] = returns_1m.rolling(20).std()
    df['return_std_60'] = returns_1m.rolling(60).std()

    # ========================
    # VOLUME
    # ========================
    df['vol_sma_20'] = df['volume'].rolling(20).mean()
    df['vol_sma_60'] = df['volume'].rolling(60).mean()
    df['vol_spike'] = df['volume'] / df['vol_sma_20'].replace(0, np.nan)

    typical_price = (df['high'] + df['low'] + df['close']) / 3
    cum_vol_price = (typical_price * df['volume']).rolling(60).sum()
    cum_vol = df['volume'].rolling(60).sum()
    df['vwap_60'] = cum_vol_price / cum_vol.replace(0, np.nan)
    df['price_vs_vwap'] = df['close'] - df['vwap_60']

    df['vol_momentum'] = (df['close'] - df['open']) * df['volume']
    df['vol_momentum_ma_20'] = df['vol_momentum'].rolling(20).mean()

    bar_range_safe = df['bar_range'].replace(0, np.nan)
    df['buy_pressure'] = (df['close'] - df['low']) / bar_range_safe
    df['buy_pressure_ma_10'] = df['buy_pressure'].rolling(10).mean()

    obv_direction = np.where(df['close'] > df['close'].shift(1), df['volume'],
                    np.where(df['close'] < df['close'].shift(1), -df['volume'], 0))
    obv = pd.Series(obv_direction, index=df.index).cumsum()
    df['obv_slope_20'] = obv - obv.shift(20)

    # ========================
    # MARKET STRUCTURE
    # ========================
    hour = df.index.hour
    minute = df.index.minute
    time_decimal = hour + minute / 60.0

    df['is_rth'] = ((time_decimal >= 9.5) & (time_decimal < 16.0)).astype(int)

    session_date = pd.Series(df.index.date, index=df.index)
    after_6pm = hour >= 18
    session_date[after_6pm] = pd.to_datetime(session_date[after_6pm]) + pd.Timedelta(days=1)
    session_date = pd.to_datetime(session_date).dt.date

    df['session_date'] = session_date
    df['session_high'] = df.groupby('session_date')['high'].cummax()
    df['session_low'] = df.groupby('session_date')['low'].cummin()
    df['dist_session_high'] = df['close'] - df['session_high']
    df['dist_session_low'] = df['close'] - df['session_low']
    df['session_range'] = df['session_high'] - df['session_low']
    session_range_safe = df['session_range'].replace(0, np.nan)
    df['session_position'] = (df['close'] - df['session_low']) / session_range_safe
    df['bars_in_session'] = df.groupby('session_date').cumcount() + 1

    # ========================
    # TIME
    # ========================
    df['hour'] = hour
    df['minute'] = minute
    df['day_of_week'] = df.index.dayofweek

    minutes_in_day = df['hour'] * 60 + df['minute']
    df['time_sin'] = np.sin(2 * np.pi * minutes_in_day / 1440)
    df['time_cos'] = np.cos(2 * np.pi * minutes_in_day / 1440)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 5)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 5)

    # ========================
    # MULTI-TIMEFRAME
    # ========================
    df['volume_5m'] = df['volume'].rolling(5).sum()
    df['range_5m'] = df['high'].rolling(5).max() - df['low'].rolling(5).min()
    df['volume_15m'] = df['volume'].rolling(15).sum()
    df['range_15m'] = df['high'].rolling(15).max() - df['low'].rolling(15).min()
    df['range_60m'] = df['high'].rolling(60).max() - df['low'].rolling(60).min()
    df['return_5m'] = df['close'] - df['close'].shift(5)
    df['return_15m'] = df['close'] - df['close'].shift(15)
    df['return_60m'] = df['close'] - df['close'].shift(60)

    # ========================
    # RVD CLASSIFICATION
    # ========================
    df = classify_rvd_vectorized(df)

    # RVD encodings
    rvd_ordinal_map = {
        'D_down': -3, 'V_down': -2, 'D_x': -1, 'R': 0,
        'V_x': 0, 'V_up': 2, 'D_up': 3, 'Unclassified': 0
    }
    df['rvd_ordinal'] = df['rvd_state'].map(rvd_ordinal_map).fillna(0)

    df['is_anchor'] = df['rvd_state'].isin(['D_up', 'D_down', 'D_x']).astype(int)

    anchor_dir_map = {'D_up': 1, 'D_down': -1, 'D_x': 0}
    df['anchor_direction'] = df['rvd_state'].map(anchor_dir_map).fillna(0)

    violation_dir_map = {'V_up': 1, 'V_down': -1, 'V_x': 0}
    df['violation_direction'] = df['rvd_state'].map(violation_dir_map).fillna(0)

    for state in ['D_up', 'D_down', 'D_x', 'R', 'V_up', 'V_down', 'V_x']:
        df[f'rvd_{state}'] = (df['rvd_state'] == state).astype(int)

    df['rvd_momentum_10'] = df['rvd_ordinal'].rolling(10).sum()
    df['rvd_momentum_20'] = df['rvd_ordinal'].rolling(20).sum()
    df['anchor_freq_20'] = df['is_anchor'].rolling(20).mean()
    df['anchor_freq_60'] = df['is_anchor'].rolling(60).mean()

    is_violation = df['rvd_state'].isin(['V_up', 'V_down', 'V_x']).astype(int)
    df['violation_freq_20'] = is_violation.rolling(20).mean()

    anchor_mask = df['is_anchor'] == 1
    block_ids = anchor_mask.cumsum()
    df['bars_since_anchor'] = df.groupby(block_ids).cumcount()

    last_anchor_dir = df['anchor_direction'].replace(0, np.nan).ffill()
    df['last_anchor_direction'] = last_anchor_dir.fillna(0)

    # ========================
    # STRING ID FEATURES
    # ========================
    df['string_block_id'] = block_ids
    df['string_length'] = df.groupby('string_block_id').cumcount() + 1
    df['ticks_in_string'] = df['bars_since_anchor']

    for state in ['R', 'V_up', 'V_down', 'V_x']:
        is_state = (df['rvd_state'] == state).astype(int)
        df[f'string_count_{state}'] = is_state.groupby(df['string_block_id']).cumsum()

    total_v = df['string_count_V_up'] + df['string_count_V_down'] + df['string_count_V_x']
    df['string_violation_ratio'] = total_v / df['string_length'].replace(0, 1)
    df['string_respect_ratio'] = df['string_count_R'] / df['string_length'].replace(0, 1)
    df['string_v_bias'] = df['string_count_V_up'] - df['string_count_V_down']

    # Previous string stats
    string_stats = df.groupby('string_block_id').agg(
        prev_string_len=('string_length', 'max'),
        prev_string_violations=('string_violation_ratio', 'last'),
        prev_string_respects=('string_respect_ratio', 'last'),
    )
    string_stats_shifted = string_stats.shift(1)
    string_stats_shifted.columns = [
        'prev_string_len', 'prev_string_violation_ratio', 'prev_string_respect_ratio'
    ]
    df = df.join(string_stats_shifted, on='string_block_id', rsuffix='_prev')
    df['prev_string_len'] = df['prev_string_len'].fillna(0)
    df['prev_string_violation_ratio'] = df['prev_string_violation_ratio'].fillna(0)
    df['prev_string_respect_ratio'] = df['prev_string_respect_ratio'].fillna(0)

    # ========================
    # WICK FEATURES
    # ========================
    body_top = np.maximum(df['open'].values, df['close'].values)
    body_bottom = np.minimum(df['open'].values, df['close'].values)

    df['upper_wick_size'] = df['high'] - body_top
    df['lower_wick_size'] = body_bottom - df['low']
    df['body_size'] = body_top - body_bottom

    body_safe = np.where(df['body_size'] == 0, 0.25, df['body_size'])
    df['upper_wick_ratio'] = df['upper_wick_size'] / body_safe
    df['lower_wick_ratio'] = df['lower_wick_size'] / body_safe
    df['total_wick_ratio'] = (df['upper_wick_size'] + df['lower_wick_size']) / body_safe

    # Wick gaps
    prev_high = df['high'].shift(1)
    prev_low = df['low'].shift(1)

    bullish_gap = (df['rvd_state'] == 'D_up') & (df['low'] > prev_high)
    df['bullish_wick_gap'] = bullish_gap.astype(int)
    df['bullish_gap_size'] = np.where(bullish_gap, df['low'] - prev_high, 0)

    bearish_gap = (df['rvd_state'] == 'D_down') & (df['high'] < prev_low)
    df['bearish_wick_gap'] = bearish_gap.astype(int)
    df['bearish_gap_size'] = np.where(bearish_gap, prev_low - df['high'], 0)

    bull_gap_top = np.where(bullish_gap, df['low'], np.nan)
    bull_gap_bot = np.where(bullish_gap, prev_high, np.nan)
    bear_gap_top = np.where(bearish_gap, prev_low, np.nan)
    bear_gap_bot = np.where(bearish_gap, df['high'], np.nan)

    df['recent_bull_gap_top'] = pd.Series(bull_gap_top, index=df.index).ffill()
    df['recent_bull_gap_bottom'] = pd.Series(bull_gap_bot, index=df.index).ffill()
    df['recent_bear_gap_top'] = pd.Series(bear_gap_top, index=df.index).ffill()
    df['recent_bear_gap_bottom'] = pd.Series(bear_gap_bot, index=df.index).ffill()

    df['dist_to_bull_gap'] = df['close'] - df['recent_bull_gap_top']
    df['dist_to_bear_gap'] = df['recent_bear_gap_bottom'] - df['close']

    df['in_bull_gap'] = ((df['close'] <= df['recent_bull_gap_top']) &
                          (df['close'] >= df['recent_bull_gap_bottom'])).astype(int)
    df['in_bear_gap'] = ((df['close'] >= df['recent_bear_gap_bottom']) &
                          (df['close'] <= df['recent_bear_gap_top'])).astype(int)

    # ========================
    # MULTI-TIMEFRAME RVD
    # ========================
    df = compute_mtf_rvd(df, 5, '5m')
    df = compute_mtf_rvd(df, 15, '15m')
    df = compute_mtf_rvd(df, 60, '60m')

    df['rvd_mtf_alignment'] = (
        np.sign(df['rvd_ordinal']) +
        np.sign(df['rvd_5m_ordinal']) +
        np.sign(df['rvd_15m_ordinal']) +
        np.sign(df['rvd_60m_ordinal'])
    )

    # Clean up helper columns
    drop_cols = ['session_date', 'session_high', 'session_low', 'rvd_state',
                 'string_block_id', 'recent_bull_gap_top', 'recent_bull_gap_bottom',
                 'recent_bear_gap_top', 'recent_bear_gap_bottom']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    return df
