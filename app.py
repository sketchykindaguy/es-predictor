"""
ES Futures 5-Minute Predictor Dashboard
========================================
Live Streamlit app showing XGBoost predictions on ES=F.
All price moves displayed in TICKS (1 tick = 0.25 points).

DISCLAIMER: This is for educational/informational purposes only.
Not financial advice. Trade at your own risk.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import pytz
import time

from src.predictor import ESPredictor
from src.features import points_to_ticks

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="ES Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================
# CUSTOM CSS
# ============================================
st.markdown("""
<style>
    /* Dark trading theme */
    .stApp {
        background-color: #0E1117;
    }

    /* Main prediction card */
    .prediction-card {
        background: linear-gradient(135deg, #1A1E2E 0%, #141824 100%);
        border: 1px solid #2A2F42;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        margin-bottom: 16px;
    }

    .price-display {
        font-size: 48px;
        font-weight: 700;
        color: #FAFAFA;
        font-family: 'SF Mono', 'Fira Code', monospace;
        letter-spacing: 1px;
    }

    .direction-up {
        color: #00CC66;
        font-size: 36px;
        font-weight: 700;
    }

    .direction-down {
        color: #FF4444;
        font-size: 36px;
        font-weight: 700;
    }

    .direction-flat {
        color: #888888;
        font-size: 36px;
        font-weight: 700;
    }

    .confidence-text {
        font-size: 14px;
        color: #8892A0;
        margin-top: 4px;
    }

    .magnitude-text {
        font-size: 24px;
        font-weight: 600;
        margin-top: 8px;
        font-family: 'SF Mono', 'Fira Code', monospace;
    }

    .rvd-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
        font-family: 'SF Mono', 'Fira Code', monospace;
        margin-top: 8px;
    }

    .rvd-anchor { background: #1a3a2a; color: #00CC66; border: 1px solid #00CC66; }
    .rvd-ranging { background: #2a2a1a; color: #CCAA00; border: 1px solid #CCAA00; }
    .rvd-violation { background: #3a1a1a; color: #FF6644; border: 1px solid #FF6644; }

    .stat-label {
        color: #6B7280;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }

    .stat-value {
        color: #FAFAFA;
        font-size: 20px;
        font-weight: 600;
        font-family: 'SF Mono', 'Fira Code', monospace;
    }

    .disclaimer {
        color: #4B5563;
        font-size: 11px;
        text-align: center;
        padding: 12px;
        border-top: 1px solid #1F2937;
        margin-top: 24px;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }

    .status-live { background-color: #00CC66; }
    .status-delayed { background-color: #CCAA00; }
    .status-offline { background-color: #FF4444; }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)


# ============================================
# INITIALIZE PREDICTOR
# ============================================
@st.cache_resource
def load_predictor():
    """Load the prediction engine (cached so it only loads once)."""
    return ESPredictor(model_dir="models")


def get_rvd_badge(rvd_state):
    """Return styled HTML badge for the RVD state."""
    if rvd_state in ['D_up', 'D_down', 'D_x']:
        css_class = 'rvd-anchor'
        label = f"⚡ {rvd_state}"
    elif rvd_state in ['V_up', 'V_down', 'V_x']:
        css_class = 'rvd-violation'
        label = f"⚠ {rvd_state}"
    elif rvd_state == 'R':
        css_class = 'rvd-ranging'
        label = f"◼ {rvd_state}"
    else:
        css_class = 'rvd-ranging'
        label = rvd_state
    return f'<span class="rvd-badge {css_class}">{label}</span>'


def get_confidence_color(confidence):
    """Return color based on confidence level."""
    if confidence >= 0.60:
        return '#00CC66'  # Green - strong
    elif confidence >= 0.50:
        return '#00AACC'  # Teal - moderate
    elif confidence >= 0.45:
        return '#CCAA00'  # Yellow - weak
    else:
        return '#666666'  # Gray - no edge


def build_confidence_gauge(confidence, direction):
    """Build a Plotly gauge for prediction confidence."""
    color = get_confidence_color(confidence)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        number={'suffix': '%', 'font': {'size': 28, 'color': '#FAFAFA'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 0, 'tickcolor': '#1A1E2E',
                     'tickfont': {'size': 10, 'color': '#4B5563'}},
            'bar': {'color': color, 'thickness': 0.7},
            'bgcolor': '#1A1E2E',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 40], 'color': '#1a1a1a'},
                {'range': [40, 50], 'color': '#1f1f1a'},
                {'range': [50, 60], 'color': '#1a2a2a'},
                {'range': [60, 100], 'color': '#1a2a1a'},
            ],
            'threshold': {
                'line': {'color': '#FAFAFA', 'width': 2},
                'thickness': 0.75,
                'value': confidence * 100,
            },
        },
    ))

    fig.update_layout(
        height=180,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#FAFAFA'},
    )

    return fig


def build_price_chart(data, prediction):
    """Build a candlestick chart with the prediction overlay."""
    if data is None or data.empty:
        return go.Figure()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['open'],
            high=data['high'],
            low=data['low'],
            close=data['close'],
            increasing_line_color='#00CC66',
            decreasing_line_color='#FF4444',
            increasing_fillcolor='#00CC66',
            decreasing_fillcolor='#FF4444',
            name='ES',
        ),
        row=1, col=1,
    )

    # Volume bars
    colors = ['#00CC66' if c >= o else '#FF4444'
              for o, c in zip(data['open'], data['close'])]

    fig.add_trace(
        go.Bar(
            x=data.index,
            y=data['volume'],
            marker_color=colors,
            opacity=0.5,
            name='Volume',
        ),
        row=2, col=1,
    )

    # Add prediction arrow / annotation if we have a valid prediction
    if prediction and prediction['status'] == 'ok' and prediction['direction'] != 'N/A':
        last_time = data.index[-1]
        last_price = prediction['current_price']
        mag_ticks = prediction['magnitude_ticks']
        mag_points = mag_ticks * 0.25  # convert ticks back to points for chart
        direction = prediction['direction']
        color = prediction['color']

        # Predicted price level
        target_price = last_price + mag_points

        fig.add_hline(
            y=target_price, line_dash="dot", line_color=color,
            line_width=1, opacity=0.6,
            annotation_text=f"{direction} {abs(mag_ticks):.0f}t → {target_price:.2f}",
            annotation_position="right",
            annotation_font_color=color,
            annotation_font_size=11,
            row=1, col=1,
        )

    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#0E1117',
        xaxis_rangeslider_visible=False,
        showlegend=False,
        font={'color': '#FAFAFA', 'size': 11},
    )

    fig.update_xaxes(
        gridcolor='#1A1E2E', showgrid=True,
        zeroline=False,
    )
    fig.update_yaxes(
        gridcolor='#1A1E2E', showgrid=True,
        zeroline=False, side='right',
    )

    return fig


def build_probability_bars(probs):
    """Build horizontal bar chart showing class probabilities."""
    labels = ['DOWN', 'FLAT', 'UP']
    values = [probs.get('DOWN', 0) * 100, probs.get('FLAT', 0) * 100, probs.get('UP', 0) * 100]
    colors = ['#FF4444', '#888888', '#00CC66']

    fig = go.Figure()

    for i, (label, val, color) in enumerate(zip(labels, values, colors)):
        fig.add_trace(go.Bar(
            y=[label],
            x=[val],
            orientation='h',
            marker_color=color,
            opacity=0.8,
            text=f'{val:.1f}%',
            textposition='inside',
            textfont={'size': 13, 'color': '#FAFAFA'},
            name=label,
        ))

    fig.update_layout(
        height=130,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis={'visible': False, 'range': [0, 100]},
        yaxis={'tickfont': {'size': 12, 'color': '#8892A0'}},
        barmode='group',
        bargap=0.3,
    )

    return fig


# ============================================
# MAIN APP
# ============================================
def main():
    predictor = load_predictor()

    # Header
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.markdown("## ES Futures 5-Min Predictor")
    with col_status:
        now_et = datetime.now(pytz.timezone('US/Eastern'))
        st.markdown(
            f'<div style="text-align:right; padding-top:12px;">'
            f'<span class="status-dot status-delayed"></span>'
            f'<span style="color:#CCAA00; font-size:12px;">DELAYED DATA</span>'
            f'<br><span style="color:#6B7280; font-size:12px;">{now_et.strftime("%a %b %d, %I:%M %p ET")}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Fetch data and predict
    with st.spinner("Fetching live data from yfinance..."):
        data = predictor.fetch_live_data()
        prediction = predictor.predict(data)

    if prediction['status'] != 'ok':
        st.error(f"⚠️ {prediction['status']}")
        st.info("The market may be closed or yfinance data unavailable. "
                "ES futures trade Sunday 6PM – Friday 5PM ET with a daily halt 5–6PM ET.")
        if st.button("🔄 Retry"):
            st.rerun()
        return

    # ============================================
    # TOP ROW: Price + Direction + Confidence
    # ============================================
    col_price, col_pred, col_gauge = st.columns([1.2, 1, 0.8])

    with col_price:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown('<div class="stat-label">CURRENT PRICE</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="price-display">{prediction["current_price"]:,.2f}</div>',
            unsafe_allow_html=True,
        )
        # RVD badge
        rvd_badge = get_rvd_badge(prediction['rvd_state'])
        st.markdown(
            f'<div style="margin-top:8px;">{rvd_badge}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="confidence-text">Data: {prediction["data_timestamp"][:19]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_pred:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown('<div class="stat-label">5-MIN PREDICTION</div>', unsafe_allow_html=True)

        dir_class = f'direction-{prediction["direction"].lower()}'
        arrow = prediction['arrow']
        direction = prediction['direction']
        mag_ticks = prediction['magnitude_ticks']

        st.markdown(
            f'<div class="{dir_class}">{arrow} {direction}</div>',
            unsafe_allow_html=True,
        )

        # Magnitude in ticks
        tick_color = prediction['color']
        sign = '+' if mag_ticks > 0 else ''
        st.markdown(
            f'<div class="magnitude-text" style="color:{tick_color};">'
            f'{sign}{mag_ticks:.0f} ticks</div>',
            unsafe_allow_html=True,
        )

        # Also show points equivalent
        pts = abs(prediction['magnitude_points'])
        st.markdown(
            f'<div class="confidence-text">({pts:.2f} pts)</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_gauge:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown('<div class="stat-label">CONFIDENCE</div>', unsafe_allow_html=True)
        gauge = build_confidence_gauge(prediction['confidence'], prediction['direction'])
        st.plotly_chart(gauge, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

    # ============================================
    # MIDDLE: Chart + Probabilities
    # ============================================
    col_chart, col_probs = st.columns([3, 1])

    with col_chart:
        history = predictor.get_price_history(data, n_bars=100)
        chart = build_price_chart(history, prediction)
        st.plotly_chart(chart, use_container_width=True, config={'displayModeBar': False})

    with col_probs:
        st.markdown('<div class="stat-label">DIRECTION PROBABILITIES</div>',
                    unsafe_allow_html=True)
        prob_chart = build_probability_bars(prediction['probabilities'])
        st.plotly_chart(prob_chart, use_container_width=True, config={'displayModeBar': False})

        # Confidence guide
        st.markdown("""
        <div style="margin-top:16px;">
            <div class="stat-label">CONFIDENCE GUIDE</div>
            <div style="font-size:12px; color:#6B7280; line-height:1.8;">
                <span style="color:#00CC66;">●</span> 60%+ Strong signal<br>
                <span style="color:#00AACC;">●</span> 50-60% Moderate<br>
                <span style="color:#CCAA00;">●</span> 45-50% Weak edge<br>
                <span style="color:#666666;">●</span> &lt;45% No edge
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ============================================
    # BOTTOM: Stats Row
    # ============================================
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.markdown('<div class="stat-label">SESSION RANGE</div>', unsafe_allow_html=True)
        if data is not None and len(data) > 0:
            today = data.index[-1].date()
            today_data = data[data.index.date == today]
            if len(today_data) > 0:
                s_high = today_data['high'].max()
                s_low = today_data['low'].min()
                s_range_ticks = points_to_ticks(s_high - s_low)
                st.markdown(
                    f'<div class="stat-value">{s_range_ticks:.0f}t</div>'
                    f'<div class="confidence-text">{s_low:.2f} – {s_high:.2f}</div>',
                    unsafe_allow_html=True,
                )

    with c2:
        st.markdown('<div class="stat-label">LAST BAR RANGE</div>', unsafe_allow_html=True)
        if data is not None:
            last = data.iloc[-1]
            bar_range_ticks = points_to_ticks(last['high'] - last['low'])
            st.markdown(f'<div class="stat-value">{bar_range_ticks:.0f}t</div>',
                        unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="stat-label">RVD STATE</div>', unsafe_allow_html=True)
        rvd = prediction['rvd_state']
        st.markdown(f'<div class="stat-value">{rvd}</div>', unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="stat-label">VOLUME (LAST BAR)</div>', unsafe_allow_html=True)
        if data is not None:
            vol = data.iloc[-1]['volume']
            st.markdown(f'<div class="stat-value">{vol:,.0f}</div>', unsafe_allow_html=True)

    with c5:
        st.markdown('<div class="stat-label">PREDICTION TIME</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="stat-value">{prediction["timestamp"]}</div>',
            unsafe_allow_html=True,
        )

    # ============================================
    # AUTO-REFRESH
    # ============================================
    st.markdown("---")

    col_refresh, col_interval = st.columns([1, 3])
    with col_refresh:
        if st.button("🔄 Refresh Now"):
            st.rerun()

    with col_interval:
        auto_refresh = st.checkbox("Auto-refresh every 60 seconds", value=False)

    if auto_refresh:
        time.sleep(60)
        st.rerun()

    # ============================================
    # DISCLAIMER
    # ============================================
    st.markdown(
        '<div class="disclaimer">'
        '⚠️ DISCLAIMER: This tool is for educational and informational purposes only. '
        'It is NOT financial advice. Past performance does not guarantee future results. '
        'Trade at your own risk. Data is delayed (yfinance free tier). '
        'Model accuracy: ~40% overall, ~70%+ on high-confidence signals only.'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
