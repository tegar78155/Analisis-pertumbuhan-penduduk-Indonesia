
from pathlib import Path
import re

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from assets.theme import apply_theme

apply_theme()

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "outputs" / "hasil_what_if.csv"

st.title("What-If Analysis")
st.caption("Analisis skenario pertumbuhan penduduk Indonesia periode 2023–2050.")

if not FILE.exists():
    st.error("File hasil_what_if.csv tidak ditemukan.")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(
        FILE,
        encoding="utf-8-sig",
        sep=None,
        engine="python"
    )

df = load_data()

def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

df.columns = [
    str(c).strip().replace("\ufeff", "")
    for c in df.columns
]

columns = {normalize(c): c for c in df.columns}

aliases = {
    "Tahun": ["tahun", "year"],
    "Pesimistis": [
        "pesimistis",
        "pessimistic",
        "pesimistis10",
        "pessimistic10"
    ],
    "Baseline": ["baseline", "dasar", "normal"],
    "Optimistis": [
        "optimistis",
        "optimistic",
        "optimistis10",
        "optimistic10"
    ]
}

mapping = {}

for target, candidates in aliases.items():
    found = next(
        (columns[x] for x in candidates if x in columns),
        None
    )

    if found is None:
        # Mencari nama kolom berdasarkan kata kunci
        for key, original in columns.items():
            if target == "Tahun" and ("tahun" in key or "year" in key):
                found = original
                break

            if target == "Pesimistis" and (
                "pesimist" in key or "pessimist" in key
            ):
                found = original
                break

            if target == "Baseline" and "baseline" in key:
                found = original
                break

            if target == "Optimistis" and (
                "optimist" in key
            ):
                found = original
                break

    mapping[target] = found

missing = [
    key for key, value in mapping.items()
    if value is None
]

if missing:
    st.error("Beberapa kolom belum berhasil dikenali.")
    st.write("Kolom yang tersedia:", list(df.columns))
    st.write("Kolom yang belum ditemukan:", missing)
    st.stop()

df = df[
    [mapping["Tahun"], mapping["Pesimistis"],
     mapping["Baseline"], mapping["Optimistis"]]
].copy()

df.columns = [
    "Tahun",
    "Pesimistis",
    "Baseline",
    "Optimistis"
]

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna().sort_values("Tahun")

if df.empty:
    st.error("Data What-If tidak valid.")
    st.stop()

latest = df.iloc[-1]

st.divider()

st.subheader(
    f"Proyeksi Penduduk Tahun {int(latest['Tahun'])}"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Pesimistis (-10%)",
    f"{latest['Pesimistis']:.2f} juta jiwa"
)

c2.metric(
    "Baseline",
    f"{latest['Baseline']:.2f} juta jiwa"
)

c3.metric(
    "Optimistis (+10%)",
    f"{latest['Optimistis']:.2f} juta jiwa"
)

st.divider()

st.subheader("Grafik Perbandingan Skenario")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["Tahun"],
    df["Pesimistis"],
    color="#60A5FA",
    linewidth=2.5,
    label="Pesimistis (-10%)"
)

ax.plot(
    df["Tahun"],
    df["Baseline"],
    color="#F59E0B",
    linewidth=2.5,
    label="Baseline"
)

ax.plot(
    df["Tahun"],
    df["Optimistis"],
    color="#34D399",
    linewidth=2.5,
    label="Optimistis (+10%)"
)

ax.set_title("Eksperimen What-If Pertumbuhan Penduduk Indonesia")
ax.set_xlabel("Tahun")
ax.set_ylabel("Jumlah Penduduk (juta jiwa)")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

st.subheader("Tabel Hasil Proyeksi")

st.dataframe(
    df.round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Interpretasi Hasil")

selisih = latest["Optimistis"] - latest["Pesimistis"]

st.write(
    f"Pada tahun {int(latest['Tahun'])}, "
    f"skenario pesimistis menghasilkan "
    f"{latest['Pesimistis']:.2f} juta jiwa."
)

st.write(
    f"Skenario baseline menghasilkan "
    f"{latest['Baseline']:.2f} juta jiwa."
)

st.write(
    f"Skenario optimistis menghasilkan "
    f"{latest['Optimistis']:.2f} juta jiwa."
)

st.info(
    f"Selisih skenario optimistis dan pesimistis "
    f"adalah {selisih:.2f} juta jiwa."
)

st.download_button(
    "Download Hasil What-If CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name="hasil_what_if.csv",
    mime="text/csv"
)

st.success(
    f"Analisis berhasil membaca {len(df)} data proyeksi."
)
