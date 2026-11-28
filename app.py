
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="PopulationLab | Indonesia",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "indonesia_population_1950_2023.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111c32;
    border-right: 1px solid #253650;
}

[data-testid="stSidebar"] * {
    color: #dbeafe;
}

.main-title {
    background: linear-gradient(120deg, #172b50, #12395c);
    border: 1px solid #294d78;
    border-radius: 20px;
    padding: 35px;
    margin-bottom: 25px;
}

.eyebrow {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.main-title h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-top: 22px;
}

.main-title p {
    color: #cbd5e1;
    font-size: 15px;
    line-height: 1.8;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #f8fafc;
    margin-top: 28px;
    margin-bottom: 15px;
}

.metric-card {
    background: #16233c;
    border: 1px solid #29415f;
    border-radius: 16px;
    padding: 20px;
    min-height: 130px;
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
}

.metric-value {
    color: #f8fafc;
    font-size: 25px;
    font-weight: 800;
    margin-top: 15px;
    overflow-wrap: anywhere;
}

.metric-caption {
    color: #60a5fa;
    font-size: 12px;
    margin-top: 8px;
}

.info-card {
    background: #16233c;
    border: 1px solid #29415f;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #60a5fa;
}

.info-card p {
    color: #cbd5e1;
    line-height: 1.7;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #29415f;
    border-radius: 12px;
}

.stButton button {
    border-radius: 10px;
    font-weight: 700;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT DATA
# =====================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    year_col = next(
        (c for c in df.columns if "year" in c or "tahun" in c),
        None
    )

    pop_col = next(
        (c for c in df.columns if "population" in c or "populasi" in c),
        None
    )

    if year_col is None or pop_col is None:
        raise ValueError(
            "Dataset harus memiliki kolom Year dan Population."
        )

    df = df.rename(columns={
        year_col: "Year",
        pop_col: "Population"
    })

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Population"] = pd.to_numeric(
        df["Population"], errors="coerce"
    )

    df = df.dropna(subset=["Year", "Population"])
    df = df.sort_values("Year").drop_duplicates("Year")
    df = df.reset_index(drop=True)

    if len(df) < 5:
        raise ValueError("Jumlah data historis terlalu sedikit.")

    # Dataset menggunakan satuan jiwa.
    # Konversi menjadi juta jiwa.
    if df["Population"].max() > 10000:
        df["Population"] = df["Population"] / 1_000_000

    return df


try:
    df = load_data()
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()


# =====================================================
# 4. PERSIAPAN MODEL LOGISTIK
# =====================================================

years = df["Year"].to_numpy(dtype=float)
population = df["Population"].to_numpy(dtype=float)

t = years - years[0]

def logistic_model(t, K, r, A):
    return K / (1 + A * np.exp(-r * t))


try:
    initial_guess = [
        max(population) * 1.3,
        0.03,
        max(population[0], 0.01)
    ]

    params, covariance = curve_fit(
        logistic_model,
        t,
        population,
        p0=initial_guess,
        bounds=(
            [max(population) * 1.001, 0.0001, 0.0001],
            [max(population) * 10, 0.2, 100]
        ),
        maxfev=50000
    )

    K, r, A = params
    logistic_prediction = logistic_model(t, K, r, A)

except Exception as e:
    st.error(f"Model logistik gagal dikalibrasi: {e}")
    st.stop()


# =====================================================
# 5. SIMULASI EULER
# =====================================================

def euler_simulation(
    initial_population,
    carrying_capacity,
    growth_rate,
    start_year,
    end_year,
    dt=1.0
):
    time_values = [float(start_year)]
    population_values = [float(initial_population)]

    current_population = float(initial_population)
    current_time = float(start_year)

    while current_time < end_year:
        step = min(dt, end_year - current_time)

        derivative = (
            growth_rate
            * current_population
            * (1 - current_population / carrying_capacity)
        )

        current_population += derivative * step
        current_time += step

        time_values.append(current_time)
        population_values.append(current_population)

    return np.array(time_values), np.array(population_values)


euler_years, euler_population = euler_simulation(
    population[0],
    K,
    r,
    years[0],
    years[-1]
)

# Interpolasi untuk evaluasi
euler_at_actual = np.interp(
    years,
    euler_years,
    euler_population
)

mae = mean_absolute_error(population, euler_at_actual)
rmse = np.sqrt(mean_squared_error(population, euler_at_actual))
r2 = r2_score(population, euler_at_actual)


# =====================================================
# 6. WHAT IF ANALYSIS
# =====================================================

future_years = np.arange(int(years[-1]), 2051)

last_population = population[-1]

# Skenario perubahan laju pertumbuhan
r_pessimistic = r * 0.90
r_baseline = r
r_optimistic = r * 1.10

def forecast_logistic(rate):
    return logistic_model(
        future_years - years[-1],
        K,
        rate,
        (K / last_population) - 1
    )

# Gunakan kondisi aktual sebagai titik awal forecast
def forecast_scenario(rate):
    A_future = K / last_population - 1
    return K / (
        1 + A_future * np.exp(
            -rate * (future_years - years[-1])
        )
    )

pessimistic = forecast_scenario(r_pessimistic)
baseline = forecast_scenario(r_baseline)
optimistic = forecast_scenario(r_optimistic)

what_if_df = pd.DataFrame({
    "Tahun": future_years,
    "Pesimistis": pessimistic,
    "Baseline": baseline,
    "Optimistis": optimistic
})


# =====================================================
# 7. FORMAT ANGKA
# =====================================================

def fmt_number(value, decimals=2):
    return f"{value:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")

def metric_card(label, value, caption):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 8. KOMPONEN GRAFIK
# =====================================================

def create_chart():
    fig, ax = plt.subplots(figsize=(11, 4.5))

    fig.patch.set_facecolor("#16233c")
    ax.set_facecolor("#16233c")

    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")

    for spine in ax.spines.values():
        spine.set_color("#334155")

    ax.grid(
        True,
        color="#334155",
        alpha=0.45,
        linestyle="--"
    )

    return fig, ax


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:20px 5px 25px 5px;">
        <h1 style="font-size:29px; font-weight:800; color:white;">
            Population<span style="color:#60a5fa;">Lab.</span>
        </h1>
        <p style="font-size:10px; letter-spacing:2px; color:#94a3b8;">
            INDONESIA POPULATION ANALYTICS
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Pilih halaman",
        [
            "Overview",
            "Data Historis",
            "Simulasi Euler",
            "Model Logistik",
            "What If Analysis"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("""
    <div style="font-size:12px;color:#94a3b8;line-height:2;">
        <b style="color:#60a5fa;">PROJECT INFORMATION</b><br>
        Project: Population Growth<br>
        Country: Indonesia<br>
        Period: 1950–2023<br>
        Method: Euler & Logistic Growth<br>
        Forecast: 2050
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption("PopulationLab | Academic Simulation Project")


# =====================================================
# 10. HEADER
# =====================================================

st.markdown("""
<div class="main-title">
    <div class="eyebrow">POPULATION ANALYTICS DASHBOARD</div>
    <h1>Indonesia Population Growth</h1>
    <p>
        Analisis pertumbuhan penduduk Indonesia menggunakan
        model Logistic Growth dan simulasi numerik metode Euler.
        Data historis periode 1950–2023.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 11. OVERVIEW
# =====================================================

if page == "Overview":

    st.markdown('<div class="section-title">Population Overview</div>',
                unsafe_allow_html=True)

    growth = (
        (population[-1] - population[0])
        / population[0]
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Populasi Terakhir",
            f"{fmt_number(population[-1])}",
            f"Tahun {int(years[-1])} | Juta jiwa"
        )

    with c2:
        metric_card(
            "Populasi Awal",
            f"{fmt_number(population[0])}",
            f"Tahun {int(years[0])} | Juta jiwa"
        )

    with c3:
        metric_card(
            "Total Pertumbuhan",
            f"{fmt_number(growth)}%",
            f"Selama {int(years[-1]-years[0])} tahun"
        )

    with c4:
        metric_card(
            "Jumlah Observasi",
            str(len(df)),
            "Data tahunan"
        )

    st.markdown(
        '<div class="section-title">Historical Population Trend</div>',
        unsafe_allow_html=True
    )

    fig, ax = create_chart()

    ax.plot(
        years,
        population,
        linewidth=2.5,
        color="#60a5fa",
        label="Data Historis"
    )

    ax.set_title(
        "Pertumbuhan Jumlah Penduduk Indonesia",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Tahun")
    ax.set_ylabel("Jumlah Penduduk (Juta Jiwa)")
    ax.legend(facecolor="#16233c", labelcolor="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        '<div class="section-title">Population Insights</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="info-card">
            <h4>Historical Growth</h4>
            <p>
            Jumlah penduduk meningkat dari
            <b>{fmt_number(population[0])} juta</b>
            pada {int(years[0])} menjadi
            <b>{fmt_number(population[-1])} juta</b>
            pada {int(years[-1])}.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <h4>Simulation Parameters</h4>
            <p>
            Kapasitas dukung model:
            <b>{fmt_number(K)} juta jiwa</b><br>
            Laju pertumbuhan:
            <b>{fmt_number(r, 4)}</b> per tahun.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 12. DATA HISTORIS
# =====================================================

elif page == "Data Historis":

    st.markdown(
        '<div class="section-title">Historical Population Dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Halaman ini menampilkan data historis penduduk Indonesia "
        "yang digunakan dalam proses pemodelan."
    )

    col1, col2 = st.columns(2)

    with col1:
        start_year = st.selectbox(
            "Tahun Awal",
            years.astype(int),
            index=0
        )

    with col2:
        end_year = st.selectbox(
            "Tahun Akhir",
            years.astype(int),
            index=len(years)-1
        )

    if start_year > end_year:
        st.warning("Tahun awal tidak boleh melebihi tahun akhir.")
    else:
        filtered = df[
            (df["Year"] >= start_year)
            & (df["Year"] <= end_year)
        ].copy()

        filtered["Population"] = filtered["Population"].round(4)

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Data Historis CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="data_historis_penduduk.csv",
            mime="text/csv"
        )

        st.markdown(
            '<div class="section-title">Historical Data Visualization</div>',
            unsafe_allow_html=True
        )

        fig, ax = create_chart()

        ax.plot(
            filtered["Year"],
            filtered["Population"],
            color="#38bdf8",
            linewidth=2.5,
            marker="o",
            markersize=3
        )

        ax.set_title("Historical Population Data")
        ax.set_xlabel("Tahun")
        ax.set_ylabel("Populasi (Juta Jiwa)")

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Statistik Deskriptif")

        stats = filtered["Population"].describe().to_frame(
            name="Populasi (Juta Jiwa)"
        )

        st.dataframe(stats, use_container_width=True)


# =====================================================
# 13. SIMULASI EULER
# =====================================================

elif page == "Simulasi Euler":

    st.markdown(
        '<div class="section-title">Numerical Simulation - Euler Method</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Simulasi pertumbuhan penduduk menggunakan pendekatan "
        "numerik metode Euler dengan persamaan pertumbuhan logistik."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        initial = st.number_input(
            "Populasi Awal (Juta)",
            min_value=0.1,
            value=float(population[0])
        )

    with col2:
        capacity = st.number_input(
            "Kapasitas Dukung (Juta)",
            min_value=1.0,
            value=float(K)
        )

    with col3:
        rate = st.number_input(
            "Laju Pertumbuhan",
            min_value=0.0001,
            max_value=1.0,
            value=float(r),
            format="%.5f"
        )

    col4, col5 = st.columns(2)

    with col4:
        dt = st.selectbox(
            "Interval Waktu",
            [0.25, 0.5, 1.0],
            index=2
        )

    with col5:
        simulation_end = st.number_input(
            "Tahun Akhir Simulasi",
            min_value=int(years[0])+1,
            max_value=2200,
            value=int(years[-1])
        )

    if st.button("Jalankan Simulasi Euler", type="primary"):

        sim_years, sim_pop = euler_simulation(
            initial,
            capacity,
            rate,
            int(years[0]),
            int(simulation_end),
            dt
        )

        result = pd.DataFrame({
            "Year": sim_years,
            "Population": sim_pop
        })

        st.success("Simulasi Euler berhasil dijalankan.")

        st.markdown("### Hasil Simulasi")

        st.metric(
            "Populasi Akhir",
            f"{fmt_number(sim_pop[-1])} juta jiwa"
        )

        st.dataframe(
            result.round(4),
            use_container_width=True,
            hide_index=True
        )

        fig, ax = create_chart()

        ax.plot(
            sim_years,
            sim_pop,
            color="#38bdf8",
            linewidth=2.5,
            label="Simulasi Euler"
        )

        ax.set_title("Euler Population Simulation")
        ax.set_xlabel("Tahun")
        ax.set_ylabel("Populasi (Juta Jiwa)")
        ax.legend(facecolor="#16233c", labelcolor="white")

        st.pyplot(fig)
        plt.close(fig)

        st.download_button(
            "Download Hasil Simulasi",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="hasil_simulasi_euler.csv",
            mime="text/csv"
        )

    st.divider()

    st.markdown("### Evaluasi Simulasi Euler")

    e1, e2, e3 = st.columns(3)

    with e1:
        metric_card("MAE", fmt_number(mae, 4), "Juta jiwa")

    with e2:
        metric_card("RMSE", fmt_number(rmse, 4), "Juta jiwa")

    with e3:
        metric_card("R-Squared", fmt_number(r2, 5), "Koefisien determinasi")


# =====================================================
# 14. MODEL LOGISTIK
# =====================================================

elif page == "Model Logistik":

    st.markdown(
        '<div class="section-title">Logistic Growth Model</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Model logistik digunakan untuk menggambarkan pertumbuhan "
        "populasi dengan mempertimbangkan kapasitas dukung lingkungan."
    )

    st.markdown("""
    <div class="info-card">
        <h4>Persamaan Model Logistik</h4>
        <p style="font-size:21px;text-align:center;">
            P(t) = K / (1 + A × e<sup>-rt</sup>)
        </p>
        <p>
            K = Kapasitas dukung lingkungan<br>
            r = Laju pertumbuhan intrinsik<br>
            A = Konstanta model<br>
            t = Waktu
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Carrying Capacity (K)", fmt_number(K, 4), "Juta jiwa")

    with c2:
        metric_card("Growth Rate (r)", fmt_number(r, 6), "Per tahun")

    with c3:
        metric_card("Parameter A", fmt_number(A, 6), "Konstanta model")

    st.markdown(
        '<div class="section-title">Model vs Historical Data</div>',
        unsafe_allow_html=True
    )

    fig, ax = create_chart()

    ax.scatter(
        years,
        population,
        color="#38bdf8",
        s=22,
        label="Data Aktual"
    )

    ax.plot(
        years,
        logistic_prediction,
        color="#f97316",
        linewidth=2.5,
        label="Model Logistik"
    )

    ax.set_title("Logistic Model Calibration")
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Populasi (Juta Jiwa)")
    ax.legend(facecolor="#16233c", labelcolor="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Evaluasi Model Logistik")

    logistic_mae = mean_absolute_error(
        population,
        logistic_prediction
    )

    logistic_rmse = np.sqrt(
        mean_squared_error(population, logistic_prediction)
    )

    logistic_r2 = r2_score(
        population,
        logistic_prediction
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("MAE", fmt_number(logistic_mae, 4), "Juta jiwa")

    with c2:
        metric_card("RMSE", fmt_number(logistic_rmse, 4), "Juta jiwa")

    with c3:
        metric_card("R-Squared", fmt_number(logistic_r2, 5), "Koefisien determinasi")

    model_table = pd.DataFrame({
        "Year": years.astype(int),
        "Actual_Population": population,
        "Logistic_Prediction": logistic_prediction
    })

    st.markdown("### Tabel Hasil Pemodelan")

    st.dataframe(
        model_table.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Hasil Model Logistik",
        data=model_table.to_csv(index=False).encode("utf-8"),
        file_name="hasil_model_logistik.csv",
        mime="text/csv"
    )


# =====================================================
# 15. WHAT IF ANALYSIS
# =====================================================

elif page == "What If Analysis":

    st.markdown(
        '<div class="section-title">Population What-If Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analisis skenario pertumbuhan penduduk Indonesia hingga "
        "tahun 2050 dengan variasi laju pertumbuhan."
    )

    st.markdown("""
    <div class="info-card">
        <h4>Scenario Definitions</h4>
        <p>
        <b>Pesimistis:</b> Laju pertumbuhan turun 10%.<br>
        <b>Baseline:</b> Laju pertumbuhan tetap.<br>
        <b>Optimistis:</b> Laju pertumbuhan naik 10%.
        </p>
    </div>
    """, unsafe_allow_html=True)

    fig, ax = create_chart()

    ax.plot(
        future_years,
        pessimistic,
        color="#38bdf8",
        linewidth=2.5,
        label="Pesimistis (-10%)"
    )

    ax.plot(
        future_years,
        baseline,
        color="#f97316",
        linewidth=2.5,
        label="Baseline"
    )

    ax.plot(
        future_years,
        optimistic,
        color="#22c55e",
        linewidth=2.5,
        label="Optimistis (+10%)"
    )

    ax.scatter(
        [years[-1]],
        [population[-1]],
        color="white",
        s=55,
        label="Populasi Aktual"
    )

    ax.set_title("Population Forecast 2023–2050")
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Populasi (Juta Jiwa)")
    ax.legend(facecolor="#16233c", labelcolor="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Hasil Proyeksi Tahun 2050")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Pesimistis",
            fmt_number(pessimistic[-1]),
            "Juta jiwa | -10%"
        )

    with c2:
        metric_card(
            "Baseline",
            fmt_number(baseline[-1]),
            "Juta jiwa | Normal"
        )

    with c3:
        metric_card(
            "Optimistis",
            fmt_number(optimistic[-1]),
            "Juta jiwa | +10%"
        )

    st.markdown("### Tabel Proyeksi")

    selected_years = [
        y for y in [2023, 2025, 2030, 2040, 2050]
        if y in future_years
    ]

    selected_indices = [
        np.where(future_years == y)[0][0]
        for y in selected_years
    ]

    selected_df = what_if_df.iloc[selected_indices].copy()

    st.dataframe(
        selected_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Hasil What-If Analysis",
        data=what_if_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_what_if.csv",
        mime="text/csv"
    )

    st.markdown("### Interpretasi Hasil")

    difference = optimistic[-1] - pessimistic[-1]

    st.markdown(f"""
    <div class="info-card">
        <h4>Analisis Skenario</h4>
        <p>
        Berdasarkan simulasi, proyeksi populasi pada tahun 2050
        berbeda sesuai perubahan laju pertumbuhan.
        Selisih antara skenario optimistis dan pesimistis
        mencapai sekitar <b>{fmt_number(difference)} juta jiwa</b>.
        </p>
        <p>
        Hasil ini merupakan simulasi berdasarkan asumsi model,
        bukan angka prediksi resmi pemerintah.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:15px;color:#64748b;">
    <b style="color:#60a5fa;">PopulationLab.</b><br>
    Indonesia Population Growth Analytics<br>
    <small>Historical Data • Euler Simulation • Logistic Model • What-If Analysis</small>
</div>
""", unsafe_allow_html=True)
