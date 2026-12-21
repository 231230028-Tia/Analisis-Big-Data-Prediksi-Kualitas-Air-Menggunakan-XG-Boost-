
from datetime import timedelta
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from xgboost import XGBRegressor


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Monitoring Kualitas Air Sungai Kapuas",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

folder_app = Path(__file__).parent

parameter = [
    "Kekeruhan",
    "pH",
    "Warna",
    "TSS",
    "TDS",
    "Salinitas"
]

satuan = {
    "Kekeruhan": "NTU",
    "pH": "",
    "Warna": "TCU",
    "TSS": "mg/L",
    "TDS": "mg/L",
    "Salinitas": "ppt"
}

nama_bulan = [
    "Januari", "Februari", "Maret", "April",
    "Mei", "Juni", "Juli", "Agustus",
    "September", "Oktober", "November", "Desember"
]


# =========================================================
# 2. STYLE DASHBOARD
# =========================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #DCE5EF;
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, #17365D, #2563EB);
        padding: 20px 16px;
        border-radius: 14px;
        color: white;
        margin-bottom: 20px;
    }

    .sidebar-brand h2 {
        color: white;
        font-size: 21px;
        margin-bottom: 5px;
    }

    .sidebar-brand p {
        color: #DBEAFE;
        font-size: 12px;
        margin-bottom: 0;
    }

    .sidebar-info {
        background-color: white;
        border: 1px solid #DCE5EF;
        padding: 14px;
        border-radius: 12px;
        font-size: 13px;
        color: #334155;
        line-height: 1.6;
    }

    .sidebar-info b {
        color: #17365D;
        display: block;
        margin-top: 5px;
    }

    .sidebar-info p {
        margin: 2px 0 12px 0;
    }

    .sidebar-info p:last-child {
        margin-bottom: 0;
    }

    div[data-testid="stMetric"] {
        background-color: #F5F8FC;
        border: 1px solid #E1E8F0;
        padding: 15px;
        border-radius: 10px;
    }

    h1, h2, h3 {
        color: #17365D;
    }

    div[role="radiogroup"] {
        gap: 10px;
    }

    div[role="radiogroup"] label {
        background-color: white;
        border: 1px solid #DCE5EF;
        padding: 12px;
        border-radius: 10px;
    }

    div.stButton > button {
        background-color: #D6EAF8;
        color: #34495E;
        border: 1px solid #B8D8F0;
        border-radius: 10px;
        font-weight: 600;
        transition: 0.3s;
    }

    div.stButton > button:hover {
        background-color: #B8D8F0;
        color: #263B50;
        border: 1px solid #A7C7E7;
    }

    div.stButton > button:active {
        background-color: #A7C7E7;
        color: #263B50;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MEMUAT DATASET
# =========================================================

@st.cache_data
def muat_data():

    path_data = folder_app / "dataset_sungai_kapuas.csv"

    if not path_data.exists():
        raise FileNotFoundError(
            "File dataset_sungai_kapuas.csv tidak ditemukan."
        )

    df = pd.read_csv(path_data)

    if "Tanggal" not in df.columns:
        raise ValueError("Kolom Tanggal tidak ditemukan.")

    kolom_tidak_ada = [
        kolom for kolom in parameter
        if kolom not in df.columns
    ]

    if kolom_tidak_ada:
        raise ValueError(
            f"Kolom berikut tidak ditemukan: {kolom_tidak_ada}"
        )

    df["Tanggal"] = pd.to_datetime(
        df["Tanggal"],
        errors="coerce"
    )

    df = df.dropna(subset=["Tanggal"])
    df = df[["Tanggal"] + parameter].copy()

    for nama in parameter:
        df[nama] = pd.to_numeric(
            df[nama],
            errors="coerce"
        )

    df = df.sort_values("Tanggal")

    df = df.drop_duplicates(
        subset="Tanggal",
        keep="last"
    )

    df = df.set_index("Tanggal")

    if df.empty:
        return df

    rentang_tanggal = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="D"
    )

    df = df.reindex(rentang_tanggal)
    df.index.name = "Tanggal"

    df[parameter] = df[parameter].interpolate(
        method="linear",
        limit_direction="both"
    )

    return df


# =========================================================
# 4. MEMUAT HASIL EVALUASI
# =========================================================

@st.cache_data
def muat_hasil_evaluasi():

    path_evaluasi = folder_app / "hasil_evaluasi.csv"
    path_prediksi = folder_app / "hasil_prediksi_test.csv"

    hasil_evaluasi = None
    hasil_prediksi = None

    if path_evaluasi.exists():
        hasil_evaluasi = pd.read_csv(path_evaluasi)

    if path_prediksi.exists():

        hasil_prediksi = pd.read_csv(path_prediksi)

        if "Tanggal" in hasil_prediksi.columns:
            hasil_prediksi["Tanggal"] = pd.to_datetime(
                hasil_prediksi["Tanggal"],
                errors="coerce"
            )

    return hasil_evaluasi, hasil_prediksi


# =========================================================
# 5. MEMUAT MODEL XGBOOST FORMAT JSON
# =========================================================

@st.cache_resource
def muat_model():

    daftar_model = []

    for i in range(len(parameter)):

        path_model = folder_app / f"model_xgboost_{i}.json"

        if not path_model.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {path_model.name}"
            )

        estimator = XGBRegressor()
        estimator.load_model(str(path_model))

        daftar_model.append(estimator)

    path_fitur = folder_app / "fitur_kolom.json"

    if not path_fitur.exists():
        raise FileNotFoundError(
            "File fitur_kolom.json tidak ditemukan."
        )

    with open(path_fitur, "r") as file:
        daftar_fitur = json.load(file)

    for estimator in daftar_model:

        jumlah_fitur_model = (
            estimator.get_booster().num_features()
        )

        if jumlah_fitur_model != len(daftar_fitur):
            raise ValueError(
                "Jumlah fitur model tidak sesuai dengan "
                "fitur_kolom.json."
            )

    return daftar_model, daftar_fitur


# =========================================================
# 6. FUNGSI FORMAT NILAI
# =========================================================

def format_nilai(nilai, nama):

    if pd.isna(nilai):
        return "-"

    if nama == "pH":
        return f"{nilai:.2f}"

    return f"{nilai:,.2f} {satuan[nama]}"


# =========================================================
# 7. FUNGSI STATUS PARAMETER PEMANTAUAN
# =========================================================

def cek_status(nama, nilai):

    if pd.isna(nilai):
        return "Data tidak tersedia"

    if nama == "pH":

        if nilai < 6.0 or nilai > 8.5:
            return "Perlu perhatian"

        return "Dalam rentang pemantauan"

    elif nama == "TDS":

        if nilai > 500:
            return "Perlu perhatian"

        return "Dalam rentang pemantauan"

    elif nama == "Salinitas":

        if nilai > 0.5:
            return "Perlu perhatian"

        return "Dalam rentang pemantauan"

    return "Perlu pemeriksaan lebih lanjut"


# =========================================================
# 8. PEMANTAUAN KUALITAS AIR
# =========================================================

def tampilkan_pemantauan(data):

    st.header("Pemantauan Kualitas Air")

    st.write(
        "Bagian ini menampilkan pola bulanan dan perubahan "
        "historis parameter kualitas air Sungai Kapuas."
    )

    # -----------------------------------------------------
    # POLA BULANAN
    # -----------------------------------------------------

    st.subheader("Pola Bulanan Historis")

    parameter_bulanan = st.selectbox(
        "Pilih parameter kualitas air",
        parameter,
        key="parameter_bulanan"
    )

    data_bulanan = data[[parameter_bulanan]].copy()

    data_bulanan["Tahun"] = data_bulanan.index.year
    data_bulanan["Bulan"] = data_bulanan.index.month

    per_bulan = (
        data_bulanan
        .groupby(["Tahun", "Bulan"])[parameter_bulanan]
        .mean()
        .unstack("Tahun")
        .reindex(range(1, 13))
    )

    rata_lima_tahun = per_bulan.mean(axis=1)

    std_lima_tahun = per_bulan.std(
        axis=1,
        ddof=0
    ).fillna(0)

    fig_bulanan = go.Figure()

    fig_bulanan.add_trace(
        go.Scatter(
            x=nama_bulan,
            y=(rata_lima_tahun - std_lima_tahun).values,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Batas bawah"
        )
    )

    fig_bulanan.add_trace(
        go.Scatter(
            x=nama_bulan,
            y=(rata_lima_tahun + std_lima_tahun).values,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(245, 180, 40, 0.20)",
            name="Sebaran antar-tahun"
        )
    )

    warna_tahun = {
        2021: "#2563EB",
        2022: "#F97316",
        2023: "#16A34A",
        2024: "#9333EA",
        2025: "#DC2626"
    }

    for tahun in per_bulan.columns:

        fig_bulanan.add_trace(
            go.Scatter(
                x=nama_bulan,
                y=per_bulan[tahun],
                mode="lines+markers",
                name=str(tahun),
                line=dict(
                    color=warna_tahun.get(tahun, "#64748B"),
                    width=1.8
                ),
                marker=dict(size=6)
            )
        )

    fig_bulanan.add_trace(
        go.Scatter(
            x=nama_bulan,
            y=rata_lima_tahun.values,
            mode="lines+markers",
            name="Rata-rata 5 tahun",
            line=dict(
                color="#B45309",
                width=3.5
            ),
            marker=dict(
                size=9,
                color="#F59E0B",
                line=dict(
                    color="#FFFFFF",
                    width=1.5
                )
            )
        )
    )

    fig_bulanan.update_layout(
        title=f"Pola Bulanan {parameter_bulanan}",
        xaxis_title="Bulan",
        yaxis_title=(
            f"Nilai ({satuan[parameter_bulanan]})"
            if satuan[parameter_bulanan]
            else "Nilai pH"
        ),
        hovermode="x unified",
        template="plotly_white",
        height=460,
        legend_title="Keterangan",
        margin=dict(l=20, r=20, t=60, b=20)
    )

    fig_bulanan.update_xaxes(
        categoryorder="array",
        categoryarray=nama_bulan
    )

    st.plotly_chart(
        fig_bulanan,
        use_container_width=True
    )

    st.caption(
        "Garis cokelat menunjukkan rata-rata lima tahun. "
        "Area kuning menunjukkan sebaran antar-rerata tahunan "
        "pada setiap bulan."
    )

    # -----------------------------------------------------
    # RINGKASAN POLA BULANAN
    # -----------------------------------------------------

    bulan_tertinggi = rata_lima_tahun.idxmax()
    bulan_terendah = rata_lima_tahun.idxmin()

    kolom1, kolom2, kolom3 = st.columns(3)

    with kolom1:
        st.metric(
            "Rata-rata 5 Tahun",
            format_nilai(
                rata_lima_tahun.mean(),
                parameter_bulanan
            )
        )

    with kolom2:
        st.metric(
            f"Tertinggi - {nama_bulan[bulan_tertinggi - 1]}",
            format_nilai(
                rata_lima_tahun.max(),
                parameter_bulanan
            )
        )

    with kolom3:
        st.metric(
            f"Terendah - {nama_bulan[bulan_terendah - 1]}",
            format_nilai(
                rata_lima_tahun.min(),
                parameter_bulanan
            )
        )

    st.divider()

    # -----------------------------------------------------
    # TREN HISTORIS DATA HARIAN
    # -----------------------------------------------------

    st.subheader("Tren Historis Data Harian")

    parameter_tren = st.selectbox(
        "Pilih parameter untuk melihat tren historis",
        parameter,
        key="parameter_tren"
    )

    tampilkan_rata = st.checkbox(
        "Tampilkan rata-rata bergerak 30 hari",
        value=True
    )

    data_tren = data[[parameter_tren]].copy()

    fig_tren = go.Figure()

    fig_tren.add_trace(
        go.Scatter(
            x=data_tren.index,
            y=data_tren[parameter_tren],
            mode="lines",
            name="Data aktual harian",
            line=dict(
                color="#2563EB",
                width=1.3
            ),
            opacity=0.65
        )
    )

    if tampilkan_rata:

        rata_bergerak = (
            data_tren[parameter_tren]
            .rolling(window=30)
            .mean()
        )

        fig_tren.add_trace(
            go.Scatter(
                x=data_tren.index,
                y=rata_bergerak,
                mode="lines",
                name="Rata-rata bergerak 30 hari",
                line=dict(
                    color="#F97316",
                    width=3
                )
            )
        )

    fig_tren.update_layout(
        title=f"Tren Historis {parameter_tren}",
        xaxis_title="Tanggal",
        yaxis_title=(
            f"Nilai ({satuan[parameter_tren]})"
            if satuan[parameter_tren]
            else "Nilai pH"
        ),
        hovermode="x unified",
        template="plotly_white",
        height=460,
        legend_title="Keterangan",
        margin=dict(l=20, r=20, t=60, b=20)
    )

    fig_tren.update_xaxes(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)"
    )

    fig_tren.update_yaxes(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)"
    )

    st.plotly_chart(
        fig_tren,
        use_container_width=True
    )

    st.caption(
        "Garis biru menunjukkan data aktual harian, "
        "sedangkan garis oranye menunjukkan rata-rata "
        "bergerak selama 30 hari."
    )


# =========================================================
# 9. EVALUASI MODEL
# =========================================================

def tampilkan_evaluasi(data):

    st.header("Evaluasi Model XGBoost")

    hasil_evaluasi, hasil_prediksi = muat_hasil_evaluasi()

    if hasil_evaluasi is None:
        st.warning(
            "File hasil_evaluasi.csv tidak ditemukan."
        )
        return

    st.subheader("Hasil Evaluasi Model")

    st.dataframe(
        hasil_evaluasi,
        use_container_width=True,
        hide_index=True
    )


    # -----------------------------------------------------
    # GRAFIK matrix EVALUASI
    # -----------------------------------------------------

    st.subheader("Visualisasi matrix Evaluasi")

    # Menyamakan format nama kolom agar lebih mudah dicocokkan
    def normalisasi_kolom(teks):
        return "".join(
            karakter.lower()
            for karakter in str(teks)
            if karakter.isalnum()
        )

    daftar_alias = {
        "MAE": ["mae"],
        "MSE": ["mse"],
        "R²": [
            "r2",
            "r²",
            "r2score",
            "r2_score",
            "rsquared",
            "rsquare",
            "r_squared"
        ]
    }

    warna_matrix = {
        "MAE": "#2563EB",
        "MSE": "#F97316",
        "R²": "#16A34A"
    }

    # Mencocokkan nama kolom dari CSV
    kolom_matrix = {}

    for nama_matrix, alias_list in daftar_alias.items():

        alias_normal = [
            normalisasi_kolom(alias)
            for alias in alias_list
        ]

        ditemukan = next(
            (
                kolom
                for kolom in hasil_evaluasi.columns
                if normalisasi_kolom(kolom) in alias_normal
            ),
            None
        )

        kolom_matrix[nama_matrix] = ditemukan

    # Menampilkan grafik secara terpisah
    kolom_grafik = st.columns(3)

    for i, nama_matrix in enumerate(["MAE", "MSE", "R²"]):

        with kolom_grafik[i]:

            kolom_ditemukan = kolom_matrix[nama_matrix]

            if kolom_ditemukan is None:

                st.warning(
                    f"Kolom {nama_matrix} tidak ditemukan "
                    "dalam hasil_evaluasi.csv."
                )
                continue

            nilai_matrix = pd.to_numeric(
                hasil_evaluasi[kolom_ditemukan],
                errors="coerce"
            )

            if nilai_matrix.notna().sum() == 0:

                st.warning(
                    f"Nilai {nama_matrix} kosong atau tidak valid."
                )
                continue

            fig_matrix = go.Figure()

            fig_matrix.add_trace(
                go.Bar(
                    x=hasil_evaluasi["Parameter"],
                    y=nilai_matrix,
                    name=nama_matrix,
                    marker_color=warna_matrix[nama_matrix],
                    text=[
                        f"{nilai:.4f}" if pd.notna(nilai) else ""
                        for nilai in nilai_matrix
                    ],
                    textposition="outside"
                )
            )

            fig_matrix.update_layout(
                title=f"Nilai {nama_matrix}",
                xaxis_title="Parameter",
                yaxis_title="Nilai",
                template="plotly_white",
                height=400,
                showlegend=False,
                margin=dict(l=10, r=10, t=60, b=20)
            )

            fig_matrix.update_xaxes(
                tickangle=-45
            )

            fig_matrix.update_yaxes(
                zeroline=True,
                zerolinewidth=1
            )

            st.plotly_chart(
                fig_matrix,
                use_container_width=True
            )


    # -----------------------------------------------------
    # AKTUAL VS PREDIKSI
    # -----------------------------------------------------

    st.subheader("Perbandingan Aktual dan Prediksi")

    if hasil_prediksi is not None:

        pilihan_parameter = st.selectbox(
            "Pilih parameter",
            parameter,
            key="evaluasi_parameter"
        )

        kolom_aktual = f"{pilihan_parameter}_Aktual"
        kolom_prediksi = f"{pilihan_parameter}_Prediksi"

        if (
            "Tanggal" in hasil_prediksi.columns
            and kolom_aktual in hasil_prediksi.columns
            and kolom_prediksi in hasil_prediksi.columns
        ):

            fig_perbandingan = go.Figure()

            fig_perbandingan.add_trace(
                go.Scatter(
                    x=hasil_prediksi["Tanggal"],
                    y=hasil_prediksi[kolom_aktual],
                    mode="lines",
                    name="Nilai aktual",
                    line=dict(
                        color="#2563EB",
                        width=1.8
                    )
                )
            )

            fig_perbandingan.add_trace(
                go.Scatter(
                    x=hasil_prediksi["Tanggal"],
                    y=hasil_prediksi[kolom_prediksi],
                    mode="lines",
                    name="Nilai prediksi",
                    line=dict(
                        color="#F97316",
                        width=1.8
                    )
                )
            )

            fig_perbandingan.update_layout(
                title=f"Aktual vs Prediksi {pilihan_parameter}",
                xaxis_title="Tanggal",
                yaxis_title=(
                    f"Nilai ({satuan[pilihan_parameter]})"
                    if satuan[pilihan_parameter]
                    else "Nilai pH"
                ),
                template="plotly_white",
                hovermode="x unified",
                height=430
            )

            st.plotly_chart(
                fig_perbandingan,
                use_container_width=True
            )

        else:
            st.warning(
                "Kolom aktual, prediksi, atau tanggal "
                "tidak ditemukan dalam hasil_prediksi_test.csv."
            )

    else:
        st.warning(
            "File hasil_prediksi_test.csv tidak ditemukan."
        )

    st.divider()

    # -----------------------------------------------------
    # KORELASI ANTARPARAMETER
    # -----------------------------------------------------

    st.subheader("Korelasi Antarparameter")

    korelasi = data[parameter].corr(method="pearson")

    fig_korelasi = px.imshow(
        korelasi,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Heatmap Korelasi Pearson"
    )

    fig_korelasi.update_layout(
        template="plotly_white",
        height=500
    )

    st.plotly_chart(
        fig_korelasi,
        use_container_width=True
    )

    st.caption(
        "Korelasi menunjukkan hubungan linear antarparameter, "
        "bukan hubungan sebab-akibat."
    )

    st.divider()

    # -----------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.subheader("Feature Importance XGBoost")

    try:

        daftar_model, daftar_fitur = muat_model()

        pengaruh = np.mean(
            [
                estimator.feature_importances_
                for estimator in daftar_model
            ],
            axis=0
        )

        hasil_importance = pd.DataFrame({
            "Fitur": daftar_fitur,
            "Importance": pengaruh
        })

        hasil_importance = hasil_importance.sort_values(
            "Importance",
            ascending=True
        )

        fig_importance = px.bar(
            hasil_importance,
            x="Importance",
            y="Fitur",
            orientation="h",
            title="Rata-rata Feature Importance Model XGBoost",
            color="Importance",
            color_continuous_scale="Blues"
        )

        fig_importance.update_layout(
            template="plotly_white",
            height=480,
            showlegend=False
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

        st.caption(
            "Feature importance merupakan rata-rata "
            "kepentingan fitur dari enam model XGBoost, "
            "bukan ukuran hubungan sebab-akibat."
        )

    except Exception as e:

        st.warning(
            f"Feature importance belum dapat ditampilkan: {e}"
        )


# =========================================================
# 10. HALAMAN SIMULASI PREDIKSI
# =========================================================

def halaman_simulasi(data):

    st.title("🔮 Simulasi Prediksi Kualitas Air")

    st.write(
        "Masukkan data kualitas air aktual untuk hari ini dan "
        "kemarin. Sistem akan memprediksi parameter kualitas air "
        "untuk satu hari berikutnya."
    )

    st.divider()

    # -----------------------------------------------------
    # MENENTUKAN TANGGAL H+1
    # -----------------------------------------------------

    tanggal_hari_ini = pd.Timestamp.now(
        tz="Asia/Pontianak"
    ).date()

    tanggal_t1 = pd.Timestamp(tanggal_hari_ini)

    tanggal_t2 = pd.Timestamp(
        tanggal_hari_ini - timedelta(days=1)
    )

    tanggal_prediksi = pd.Timestamp(
        tanggal_hari_ini + timedelta(days=1)
    )

    st.subheader("Periode Prediksi")

    kolom_tanggal1, kolom_tanggal2, kolom_tanggal3 = st.columns(3)

    with kolom_tanggal1:
        st.metric(
            "Data Kemarin (t-2)",
            tanggal_t2.strftime("%d-%m-%Y")
        )

    with kolom_tanggal2:
        st.metric(
            "Data Hari Ini (t-1)",
            tanggal_t1.strftime("%d-%m-%Y")
        )

    with kolom_tanggal3:
        st.metric(
            "Tanggal Prediksi",
            tanggal_prediksi.strftime("%d-%m-%Y")
        )

    st.info(
        "Masukkan hasil pengukuran aktual sesuai tanggal yang "
        "ditampilkan. Data kemarin dan hari ini digunakan untuk "
        "memprediksi kualitas air besok."
    )

    st.divider()

    # -----------------------------------------------------
    # INPUT DATA KEMARIN (t-2)
    # -----------------------------------------------------

    st.subheader(
        f"Data Kualitas Air Kemarin (t-2) — "
        f"{tanggal_t2.strftime('%d-%m-%Y')}"
    )

    nilai_t2 = {}

    kolom_t2 = st.columns(3)

    for i, nama in enumerate(parameter):

        with kolom_t2[i % 3]:

            nilai_t2[nama] = st.number_input(
                f"{nama} ({satuan[nama]})",
                value=0.0,
                key=f"t2_{nama}"
            )

    st.divider()

    # -----------------------------------------------------
    # INPUT DATA HARI INI (t-1)
    # -----------------------------------------------------

    st.subheader(
        f"Data Kualitas Air Hari Ini (t-1) — "
        f"{tanggal_t1.strftime('%d-%m-%Y')}"
    )

    nilai_t1 = {}

    kolom_t1 = st.columns(3)

    for i, nama in enumerate(parameter):

        with kolom_t1[i % 3]:

            nilai_t1[nama] = st.number_input(
                f"{nama} ({satuan[nama]})",
                value=0.0,
                key=f"t1_{nama}"
            )

    st.divider()

    # -----------------------------------------------------
    # TOMBOL PREDIKSI
    # -----------------------------------------------------

    if st.button(
        "🔮 Prediksi Kualitas Air Besok",
        use_container_width=True
    ):

        try:

            # ---------------------------------------------
            # MEMUAT MODEL DAN FITUR
            # ---------------------------------------------

            model, fitur_kolom = muat_model()

            if len(model) != len(parameter):
                raise ValueError(
                    "Jumlah model tidak sesuai dengan jumlah "
                    "parameter kualitas air."
                )

            # ---------------------------------------------
            # NORMALISASI NAMA FITUR
            # ---------------------------------------------

            def normalisasi_nama(teks):

                return (
                    str(teks)
                    .lower()
                    .replace(" ", "")
                    .replace("_", "")
                    .replace("-", "")
                    .replace(".", "")
                )

            # ---------------------------------------------
            # MENYIAPKAN FITUR INPUT
            # ---------------------------------------------

            fitur_input = []

            for nama_fitur in fitur_kolom:

                fitur_normal = normalisasi_nama(nama_fitur)

                nilai_fitur = None

                if fitur_normal == "bulan":

                    nilai_fitur = tanggal_prediksi.month

                elif fitur_normal in [
                    "haridalamtahun",
                    "dayofyear"
                ]:

                    nilai_fitur = tanggal_prediksi.dayofyear

                else:

                    for nama in parameter:

                        nama_normal = normalisasi_nama(nama)

                        if fitur_normal.startswith(nama_normal):

                            bagian_lag = fitur_normal[
                                len(nama_normal):
                            ]

                            if bagian_lag in ["t1", "lag1"]:

                                nilai_fitur = nilai_t1[nama]
                                break

                            elif bagian_lag in ["t2", "lag2"]:

                                nilai_fitur = nilai_t2[nama]
                                break

                if nilai_fitur is None:

                    raise ValueError(
                        f"Nama fitur '{nama_fitur}' tidak dapat "
                        f"dicocokkan dengan fitur input. "
                        f"Periksa isi fitur_kolom.json dan "
                        f"penamaan fitur pada notebook."
                    )

                fitur_input.append(nilai_fitur)

            # ---------------------------------------------
            # MEMBENTUK DATA INPUT MODEL
            # ---------------------------------------------

            X_input = pd.DataFrame(
                [fitur_input],
                columns=fitur_kolom
            )

            # ---------------------------------------------
            # MELAKUKAN PREDIKSI DENGAN ENAM MODEL
            # ---------------------------------------------

            hasil_prediksi = []

            for model_parameter in model:

                prediksi = model_parameter.predict(X_input)

                hasil_prediksi.append(
                    float(prediksi[0])
                )

            hasil_prediksi = np.array(hasil_prediksi)

            # ---------------------------------------------
            # ACUAN STATUS KUALITAS AIR
            # ---------------------------------------------

            # Acuan sementara: kelas II.
            # Pastikan kelas air sesuai peruntukan sungai.

            baku_mutu = {
                "pH": {
                    "min": 6,
                    "max": 9
                },
                "Warna": {
                    "max": 50
                },
                "TSS": {
                    "max": 50
                },
                "TDS": {
                    "max": 1000
                }
            }

            status_prediksi = []
            acuan_prediksi = []

            for i, nama in enumerate(parameter):

                nilai = float(hasil_prediksi[i])

                if nama == "pH":

                    if (
                        baku_mutu["pH"]["min"]
                        <= nilai
                        <= baku_mutu["pH"]["max"]
                    ):

                        status = "Memenuhi baku mutu"

                    else:

                        status = "Tidak memenuhi baku mutu"

                    acuan = "PP No. 22 Tahun 2021"

                elif nama in ["Warna", "TSS", "TDS"]:

                    batas = baku_mutu[nama]["max"]

                    if nilai <= batas:

                        status = "Memenuhi baku mutu"

                    else:

                        status = "Tidak memenuhi baku mutu"

                    acuan = "PP No. 22 Tahun 2021"

                elif nama == "Kekeruhan":

                    if nilai < 3:

                        status = "Di bawah batas pembanding"

                    else:

                        status = "Di atas batas pembanding"

                    acuan = (
                        "Permenkes No. 2 Tahun 2023 "
                        "(air minum)"
                    )

                else:

                    status = "Informasi hasil prediksi"

                    acuan = (
                        "Tidak ada batas langsung "
                        "pada acuan tersebut"
                    )

                status_prediksi.append(status)
                acuan_prediksi.append(acuan)

            # ---------------------------------------------
            # MEMBUAT TABEL HASIL PREDIKSI
            # ---------------------------------------------

            hasil = pd.DataFrame({

                "Parameter": parameter,

                "Hasil Prediksi": [
                    round(float(nilai), 3)
                    for nilai in hasil_prediksi
                ],

                "Satuan": [
                    satuan[nama]
                    for nama in parameter
                ],

                "Status": status_prediksi,

                "Acuan": acuan_prediksi

            })

            # ---------------------------------------------
            # MENAMPILKAN HASIL PREDIKSI
            # ---------------------------------------------

            st.success("Prediksi berhasil dilakukan!")

            st.subheader(
                f"Hasil Prediksi Kualitas Air "
                f"{tanggal_prediksi.strftime('%d-%m-%Y')}"
            )

            st.subheader("Ringkasan Hasil Prediksi")

            kolom_hasil = st.columns(3)

            for i, nama in enumerate(parameter):

                with kolom_hasil[i % 3]:

                    nilai = float(hasil_prediksi[i])
                    status = status_prediksi[i]

                    st.metric(
                        label=nama,
                        value=f"{nilai:.3f} {satuan[nama]}"
                    )

                    if status == "Memenuhi baku mutu":

                        st.success(status)

                    elif status == "Tidak memenuhi baku mutu":

                        st.error(status)

                    elif status == "Di bawah batas pembanding":

                        st.success(status)

                    elif status == "Di atas batas pembanding":

                        st.warning(status)

                    else:

                        st.info(status)

            st.divider()

            st.subheader("Detail Status Kualitas Air")

            st.dataframe(
                hasil,
                use_container_width=True,
                hide_index=True
            )

            # ---------------------------------------------
            # KETERANGAN ACUAN
            # ---------------------------------------------

            st.info(
                """
                **Keterangan acuan penilaian:**

                - pH, warna, TSS, dan TDS menggunakan baku mutu
                  air sungai kelas II berdasarkan PP No. 22
                  Tahun 2021 Lampiran VI.
                - Kekeruhan menggunakan batas pembanding air
                  minum Permenkes No. 2 Tahun 2023, yaitu
                  kurang dari 3 NTU. Batas ini bukan baku mutu
                  air sungai.
                - Salinitas ditampilkan sebagai informasi hasil
                  prediksi karena tidak memiliki batas langsung
                  pada acuan tersebut.
                """
            )

            # ---------------------------------------------
            # DOWNLOAD HASIL PREDIKSI
            # ---------------------------------------------

            hasil_download = hasil.copy()

            hasil_download.insert(
                0,
                "Tanggal Prediksi",
                tanggal_prediksi.strftime("%Y-%m-%d")
            )

            csv = hasil_download.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="📥 Download Hasil Prediksi (CSV)",
                data=csv,
                file_name=(
                    f"hasil_prediksi_"
                    f"{tanggal_prediksi.strftime('%Y%m%d')}.csv"
                ),
                mime="text/csv",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat melakukan prediksi: {e}"
            )


# =========================================================
# 11. HALAMAN PEMANTAUAN DAN EVALUASI
# =========================================================

def halaman_pemantauan_evaluasi(data):

    tab1, tab2 = st.tabs([
        "📊 Pemantauan Kualitas Air",
        "📈 Evaluasi Model"
    ])

    with tab1:
        tampilkan_pemantauan(data)

    with tab2:
        tampilkan_evaluasi(data)


# =========================================================
# 12. SIDEBAR
# =========================================================

st.sidebar.markdown("""
<div class="sidebar-brand">
    <h2>💧 Water Quality</h2>
    <p>Monitoring & Prediction Dashboard</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### Navigasi")

pilihan_menu = st.sidebar.radio(
    "Pilih halaman dashboard",
    [
        "🔮 Simulasi Prediksi",
        "📊 Pemantauan & Evaluasi"
    ],
    index=0,
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### Informasi Penelitian")

st.sidebar.markdown("""
<div class="sidebar-info">
    <b>Objek Penelitian</b>
    <p>Sungai Kapuas</p>
    <b>Algoritma</b>
    <p>Extreme Gradient Boosting (XGBoost)</p>
    <b>Parameter</b>
    <p>Kekeruhan, pH, Warna, TSS, TDS, dan Salinitas</p>
    <b>Periode Data</b>
    <p>2021–2025</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.caption(
    "Dashboard penelitian kualitas air Sungai Kapuas"
)


# =========================================================
# 13. MENJALANKAN APLIKASI
# =========================================================

try:

    data_harian = muat_data()

    if data_harian.empty:

        st.error("Dataset tidak memiliki data.")
        st.stop()

    if pilihan_menu == "🔮 Simulasi Prediksi":

        halaman_simulasi(data_harian)

    elif pilihan_menu == "📊 Pemantauan & Evaluasi":

        halaman_pemantauan_evaluasi(data_harian)

except Exception as e:

    st.error(
        f"Terjadi kesalahan saat menjalankan dashboard: {e}"
    )
