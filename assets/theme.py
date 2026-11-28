
import streamlit as st
import matplotlib.pyplot as plt


def apply_theme():
    st.markdown("""
    <style>
    /* GLOBAL BACKGROUND */
    .stApp {
        background: #0b1220;
        color: #f1f5f9;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #101b30;
        border-right: 1px solid #263a59;
    }

    [data-testid="stSidebar"] * {
        color: #dbeafe;
    }

    /* MAIN CONTENT */
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3, h4 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }

    p, label, span {
        color: #cbd5e1;
    }

    /* METRIC CARDS */
    [data-testid="stMetric"] {
        background: #15243d;
        border: 1px solid #263f63;
        padding: 22px;
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.15);
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 750;
    }

    [data-testid="stMetricDelta"] {
        color: #60a5fa !important;
    }

    /* DATAFRAME */
    [data-testid="stDataFrame"] {
        background: #15243d;
        border: 1px solid #263f63;
        border-radius: 12px;
        overflow: hidden;
    }

    /* BUTTON */
    .stDownloadButton button,
    .stButton button {
        background: #2563eb;
        color: white !important;
        border: 1px solid #3b82f6;
        border-radius: 9px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        transition: 0.2s ease;
    }

    .stDownloadButton button:hover,
    .stButton button:hover {
        background: #1d4ed8;
        border-color: #60a5fa;
    }

    /* DIVIDER */
    hr {
        border-color: #263a59 !important;
    }

    /* INFO AND ALERT */
    [data-testid="stAlert"] {
        background: #15243d;
        border: 1px solid #2c4770;
        border-radius: 10px;
    }

    /* INPUT */
    input, textarea {
        background: #15243d !important;
        color: #f8fafc !important;
    }

    /* CHART */
    [data-testid="stImage"] img {
        border-radius: 12px;
    }
    </style>
    """, unsafe_allow_html=True)

    # Grafik mengikuti tema dark navy
    plt.rcParams.update({
        "figure.facecolor": "#15243d",
        "axes.facecolor": "#15243d",
        "axes.edgecolor": "#526783",
        "axes.labelcolor": "#dbeafe",
        "axes.titlecolor": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334765",
        "legend.facecolor": "#1e3150",
        "legend.edgecolor": "#334765",
        "savefig.facecolor": "#15243d"
    })
