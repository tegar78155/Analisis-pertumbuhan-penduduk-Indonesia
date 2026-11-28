
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from assets.theme import apply_theme

apply_theme()

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "indonesia_population_1950_2023.csv"

st.title("Data Historis Penduduk Indonesia")
st.caption("Analisis perkembangan jumlah penduduk Indonesia periode 1950–2023.")

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        return None

    data = pd.read_csv(DATA_FILE)
    data.columns = data.columns.str.strip()
    return data

df = load_data()

if df is None:
    st.error("Dataset tidak ditemukan. Periksa folder data.")
    st.stop()

required = ["Year", "Population"]

if not all(col in df.columns for col in required):
    st.error("Dataset harus memiliki kolom Year dan Population.")
    st.stop()

df = df[required].copy()
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Population"] = pd.to_numeric(df["Population"], errors="coerce")
df = df.dropna().sort_values("Year")

if df.empty:
    st.error("Dataset kosong atau tidak valid.")
    st.stop()

first = df.iloc[0]
last = df.iloc[-1]

growth = (
    (last["Population"] / first["Population"]) - 1
) * 100

st.divider()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Populasi Awal",
    f"{first['Population'] / 1e6:.2f} juta"
)

c2.metric(
    "Populasi Terakhir",
    f"{last['Population'] / 1e6:.2f} juta"
)

c3.metric(
    "Total Pertumbuhan",
    f"{growth:.2f}%"
)

st.divider()

st.subheader("Grafik Pertumbuhan Penduduk")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["Year"],
    df["Population"] / 1e6,
    color="#60A5FA",
    marker="o",
    markersize=3,
    linewidth=2.5,
    label="Jumlah Penduduk"
)

ax.set_title("Pertumbuhan Jumlah Penduduk Indonesia (1950–2023)")
ax.set_xlabel("Tahun")
ax.set_ylabel("Jumlah Penduduk (juta jiwa)")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

st.subheader("Tabel Data Historis")

display_df = df.copy()
display_df["Population"] = display_df["Population"].map(
    lambda x: f"{x:,.0f}"
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Data Historis CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name="data_historis_penduduk.csv",
    mime="text/csv"
)

st.info(
    f"Dataset memiliki {len(df)} observasi, "
    f"mulai tahun {int(first['Year'])} "
    f"sampai {int(last['Year'])}."
)
