
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from assets.theme import apply_theme

apply_theme()

# ==========================================
# 1. KONFIGURASI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "outputs" / "hasil_simulasi_euler.csv"

st.title("Model Pertumbuhan Logistik")
st.caption(
    "Analisis pertumbuhan penduduk Indonesia "
    "menggunakan model Logistic Growth."
)

# ==========================================
# 2. MEMBACA DATA HISTORIS
# ==========================================

if not FILE.exists():
    st.error("File hasil_simulasi_euler.csv tidak ditemukan.")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(FILE, encoding="utf-8-sig")

df = load_data()

df.columns = [
    str(col).strip().replace("\ufeff", "")
    for col in df.columns
]

required = ["Year", "Actual_Population"]

if not all(col in df.columns for col in required):
    st.error("Kolom dataset tidak sesuai.")
    st.write("Kolom yang ditemukan:", list(df.columns))
    st.stop()

df = df[["Year", "Actual_Population"]].copy()

df.columns = ["Year", "Population"]

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Population"] = pd.to_numeric(
    df["Population"], errors="coerce"
)

df = df.dropna().sort_values("Year")

if df.empty:
    st.error("Dataset historis kosong.")
    st.stop()

# Data notebook sudah dalam juta jiwa.
# Konversi hanya jika data ternyata masih berupa orang.
if df["Population"].median() > 10000:
    df["Population"] = df["Population"] / 1_000_000

# ==========================================
# 3. PARAMETER MODEL LOGISTIK
# ==========================================

K = 355.2295
r = 0.037778
A = 4.355589

tahun_awal = int(df["Year"].min())
tahun_akhir = int(df["Year"].max())

def logistic(t):
    return K / (1 + A * np.exp(-r * t))

t = df["Year"].to_numpy() - tahun_awal

aktual = df["Population"].to_numpy()
prediksi = logistic(t)

# ==========================================
# 4. EVALUASI MODEL
# ==========================================

mae = np.mean(np.abs(aktual - prediksi))

rmse = np.sqrt(
    np.mean((aktual - prediksi) ** 2)
)

ss_res = np.sum((aktual - prediksi) ** 2)
ss_tot = np.sum((aktual - np.mean(aktual)) ** 2)

r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

# ==========================================
# 5. RINGKASAN PARAMETER
# ==========================================

st.divider()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Kapasitas Dukung (K)",
    f"{K:.4f} juta jiwa"
)

c2.metric(
    "Laju Pertumbuhan (r)",
    f"{r:.6f}"
)

c3.metric(
    "Parameter A",
    f"{A:.6f}"
)

st.divider()

# ==========================================
# 6. GRAFIK MODEL LOGISTIK
# ==========================================

st.subheader("Grafik Pertumbuhan Model Logistik")

tahun_prediksi = np.arange(tahun_awal, 2051)

populasi_prediksi = logistic(
    tahun_prediksi - tahun_awal
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.scatter(
    df["Year"],
    aktual,
    color="#60A5FA",
    s=24,
    label="Data Aktual",
    zorder=3
)

ax.plot(
    tahun_prediksi,
    populasi_prediksi,
    color="#34D399",
    linewidth=2.5,
    label="Model Logistik"
)

ax.set_title(
    "Pertumbuhan Penduduk Indonesia (1950–2050)"
)

ax.set_xlabel("Tahun")
ax.set_ylabel("Jumlah Penduduk (juta jiwa)")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)

st.divider()

# ==========================================
# 7. EVALUASI MODEL
# ==========================================

st.subheader("Evaluasi Model Logistik")

c1, c2, c3 = st.columns(3)

c1.metric("MAE", f"{mae:.4f} juta jiwa")
c2.metric("RMSE", f"{rmse:.4f} juta jiwa")
c3.metric("R²", f"{r2:.6f}")

st.divider()

# ==========================================
# 8. PERSAMAAN MODEL
# ==========================================

st.subheader("Persamaan Model")

st.latex(
    r"N(t)=\frac{K}{1+Ae^{-rt}}"
)

st.write(
    "Keterangan:"
)

st.write(f"- K = {K:.4f} juta jiwa")
st.write(f"- r = {r:.6f} per tahun")
st.write(f"- A = {A:.6f}")
st.write(f"- Populasi awal = {aktual[0]:.4f} juta jiwa")

st.divider()

# ==========================================
# 9. TABEL PROYEKSI
# ==========================================

st.subheader("Tabel Proyeksi Penduduk")

hasil = pd.DataFrame({
    "Tahun": tahun_prediksi,
    "Populasi_Logistik": populasi_prediksi
})

st.dataframe(
    hasil.round(4),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label="Download Hasil Model Logistik",
    data=hasil.to_csv(index=False).encode("utf-8"),
    file_name="hasil_model_logistik.csv",
    mime="text/csv"
)

# ==========================================
# 10. STATUS DATA
# ==========================================

st.divider()

st.success(
    f"Model berhasil dijalankan menggunakan "
    f"{len(df)} observasi historis periode "
    f"{tahun_awal}–{tahun_akhir}."
)

st.caption(
    "PopulationLab | Indonesia Population Growth Analytics"
)
