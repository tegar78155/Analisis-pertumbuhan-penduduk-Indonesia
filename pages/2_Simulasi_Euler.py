
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from assets.theme import apply_theme

apply_theme()

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "outputs" / "hasil_simulasi_euler.csv"

st.title("Simulasi Pertumbuhan Penduduk")
st.caption("Simulasi numerik menggunakan metode Euler dan perbandingan dengan data aktual.")

if not FILE.exists():
    st.error("File hasil_simulasi_euler.csv tidak ditemukan.")
    st.stop()

@st.cache_data
def load_data():
    data = pd.read_csv(FILE)
    data.columns = data.columns.str.strip()
    return data

df = load_data()

required = [
    "Year",
    "Actual_Population",
    "Euler_Population"
]

if not all(col in df.columns for col in required):
    st.error(f"Kolom dataset tidak sesuai. Dibutuhkan: {required}")
    st.stop()

for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required).sort_values("Year")

if df.empty:
    st.error("Tidak ada data simulasi yang valid.")
    st.stop()

df["Error"] = df["Euler_Population"] - df["Actual_Population"]
df["Absolute_Error"] = df["Error"].abs()

mae = df["Absolute_Error"].mean()
rmse = np.sqrt((df["Error"] ** 2).mean())

mape = (
    (df["Absolute_Error"] / df["Actual_Population"].abs())
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
    .mean() * 100
)

st.divider()

c1, c2, c3 = st.columns(3)

c1.metric("MAE", f"{mae:.4f} juta jiwa")
c2.metric("RMSE", f"{rmse:.4f} juta jiwa")
c3.metric("MAPE", f"{mape:.2f}%")

st.divider()

st.subheader("Grafik Perbandingan Pertumbuhan")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["Year"],
    df["Actual_Population"],
    color="#60A5FA",
    linewidth=2.5,
    label="Data Aktual"
)

ax.plot(
    df["Year"],
    df["Euler_Population"],
    color="#F59E0B",
    linestyle="--",
    linewidth=2.5,
    label="Simulasi Euler"
)

ax.set_title("Perbandingan Pertumbuhan Penduduk Indonesia")
ax.set_xlabel("Tahun")
ax.set_ylabel("Jumlah Penduduk (juta jiwa)")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

st.subheader("Hasil Lima Tahun Pertama")

st.dataframe(
    df.head(5).round(4),
    use_container_width=True,
    hide_index=True
)

st.subheader("Hasil Lima Tahun Terakhir")

st.dataframe(
    df.tail(5).round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Seluruh Hasil Simulasi")

st.dataframe(
    df.round(4),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Hasil Simulasi Euler",
    df.to_csv(index=False).encode("utf-8"),
    file_name="hasil_simulasi_euler.csv",
    mime="text/csv"
)

st.info(
    f"Simulasi mencakup {len(df)} data tahunan "
    f"dari {int(df['Year'].min())} "
    f"sampai {int(df['Year'].max())}."
)
