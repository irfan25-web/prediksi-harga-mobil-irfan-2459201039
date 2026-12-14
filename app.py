
import os
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Harga Mobil",
    page_icon="🚗",
    layout="wide"
)

# ==========================================
# MEMUAT MODEL MACHINE LEARNING
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "model_prediksi_harga_mobil.pkl"
)

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(
        "File model tidak ditemukan! "
        "Pastikan model_prediksi_harga_mobil.pkl "
        "berada dalam folder yang sama dengan app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ==========================================
# DESAIN CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #f1f5fb;
    color: #10234d;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
}

header {
    visibility: hidden;
}

.navbar {
    background: white;
    padding: 15px 25px;
    border-radius: 14px;
    margin-bottom: 22px;
    color: #10234d;
    font-size: 23px;
    font-weight: 800;
    border: 1px solid #dce5f3;
}

.hero {
    background: linear-gradient(110deg, #10234d, #1764c0);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
}

.card {
    background: white;
    padding: 22px;
    border-radius: 17px;
    border: 1px solid #dce5f3;
    margin-bottom: 18px;
}

.card h3 {
    color: #10234d;
}

.result {
    background: linear-gradient(135deg, #10234d, #1764c0);
    color: white;
    padding: 30px 20px;
    border-radius: 18px;
    text-align: center;
}

.result h3 {
    color: #dbeafe;
}

.result h1 {
    color: white;
    font-size: 35px;
}

.info {
    background: white;
    padding: 23px;
    border: 1px solid #dce5f3;
    border-radius: 17px;
    margin-top: 18px;
    color: #10234d;
}

div[data-testid="stForm"] {
    background: white;
    padding: 20px;
    border: 1px solid #dce5f3;
    border-radius: 17px;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #155bd5;
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 48px;
}

div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #1045a5;
    color: white;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

/* Memperjelas label form */
.stApp label {
    color: #10234d !important;
    font-weight: 700 !important;
}

.stApp input,
.stApp textarea {
    color: #10234d !important;
}

.stApp div[data-baseweb="select"] span {
    color: #10234d !important;
}

.stApp input::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}

/* Memperbaiki warna kolom input */
.stApp input,
.stApp textarea {
    background-color: #ffffff !important;
    color: #10234d !important;
    border-color: #cbd5e1 !important;
}

div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #10234d !important;
    border-color: #cbd5e1 !important;
}

div[data-baseweb="select"] span {
    color: #10234d !important;
}

div[data-testid="stNumberInput"] button {
    color: #10234d !important;
    background-color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER APLIKASI
# ==========================================

st.html("""
<div class="info">
    <h3>ⓘ Tentang Sistem</h3>

    <p>
        Menggunakan algoritma Random Forest Regression
        untuk memprediksi harga mobil bekas berdasarkan
        spesifikasi kendaraan.
    </p>

    <hr>

    <b>📊 Dataset</b>
    <p>Iklan mobil bekas OLX tahun 2019.</p>

    <b>⚙️ Metode</b>
    <p>Random Forest Regression.</p>

    <b>🎯 Tujuan</b>
    <p>Memberikan estimasi harga mobil bekas.</p>
</div>
""")

# ==========================================
# LAYOUT UTAMA
# ==========================================

kiri, kanan = st.columns([1.55, 1])

hasil = None

# ==========================================
# FORM INPUT KENDARAAN
# ==========================================

with kiri:

    st.markdown("""
    <div class="card">
        <h3>🚘 Spesifikasi Kendaraan</h3>
        <p>
            Lengkapi informasi mobil untuk mendapatkan estimasi harga.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("form_prediksi"):

        c1, c2 = st.columns(2)

        with c1:

            merek = st.selectbox(
                "Merek Mobil",
                [
                    "Toyota", "Honda", "Suzuki", "Mitsubishi",
                    "Daihatsu", "BMW", "Mercedes-Benz", "Hyundai",
                    "KIA", "Isuzu", "Lain-lain"
                ]
            )

            model_mobil = st.text_input(
                "Model Mobil",
                "Avanza"
            )

            varian = st.text_input(
                "Varian Mobil",
                "G"
            )

            tahun = st.number_input(
                "Tahun Produksi",
                1980, 2026, 2018
            )

            jarak = st.number_input(
                "Jarak Tempuh (km)",
                0, 1000000, 50000
            )

            bahan = st.selectbox(
                "Tipe Bahan Bakar",
                ["Bensin", "Diesel", "Listrik", "Hybrid"]
            )

            warna = st.selectbox(
                "Warna",
                [
                    "Hitam", "Putih", "Silver", "Abu-abu",
                    "Merah", "Biru", "Lainnya"
                ]
            )

        with c2:

            transmisi = st.selectbox(
                "Transmisi",
                ["Manual", "Automatic", "Automatic Triptonic"]
            )

            bodi = st.selectbox(
                "Tipe Bodi",
                [
                    "Sedan", "SUV", "Hatchback", "Minibus",
                    "Pick-up", "Coupe", "Compact & City Car",
                    "Tidak diketahui"
                ]
            )

            kapasitas = st.selectbox(
                "Kapasitas Mesin",
                [
                    ">1.000 - 1.500 cc",
                    ">1.500 - 2.000 cc",
                    ">2.000 - 3.000 cc",
                    ">3.000 cc",
                    "Tidak diketahui"
                ]
            )

            lokasi = st.text_input(
                "Lokasi",
                "Jakarta Selatan, Jakarta D.K.I."
            )

            penjual = st.selectbox(
                "Tipe Penjual",
                ["Individu", "Diler", "Tidak diketahui"]
            )

            penggerak = st.selectbox(
                "Sistem Penggerak",
                [
                    "4X2",
                    "Front Wheel Drive (FWD)",
                    "Rear Wheel Drive (RWD)",
                    "4X4",
                    "All Wheel Drive (AWD)",
                    "Tidak diketahui"
                ]
            )

        submit = st.form_submit_button(
            "🔍 Prediksi Harga Mobil"
        )

    # ======================================
    # PROSES PREDIKSI
    # ======================================

    if submit:

        data = pd.DataFrame([{
            "Merek": merek,
            "Model": model_mobil,
            "Varian": varian,
            "Tahun": tahun,
            "Jarak_tempuh": jarak,
            "Tipe bahan bakar": bahan,
            "Warna": warna,
            "Transmisi": transmisi,
            "Tipe bodi": bodi,
            "Kapasitas mesin": kapasitas,
            "Lokasi": lokasi,
            "Tipe Penjual": penjual,
            "Sistem Penggerak": penggerak
        }])

        try:
            hasil = float(model.predict(data)[0])

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")

# ==========================================
# TAMPILAN HASIL
# ==========================================

with kanan:

    if hasil is not None:

        st.markdown(f"""
        <div class="result">
            <h3>✨ Estimasi Harga Mobil</h3>
            <h1>Rp {hasil:,.0f}</h1>
            <p>
                Hasil estimasi berdasarkan spesifikasi kendaraan.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result">
            <h3>✨ Estimasi Harga Mobil</h3>
            <h1>Siap Memprediksi</h1>
            <p>
                Isi spesifikasi kendaraan, lalu tekan tombol prediksi.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info">
        <h3>ⓘ Tentang Sistem</h3>

        <p>
            Menggunakan algoritma Random Forest Regression
            untuk memprediksi harga mobil bekas berdasarkan
            spesifikasi kendaraan.
        </p>

        <hr>

        <b>📊 Dataset</b>
        <p>Iklan mobil bekas OLX tahun 2019.</p>

        <b>⚙️ Metode</b>
        <p>Random Forest Regression.</p>

        <b>🎯 Tujuan</b>
        <p>Memberikan estimasi harga mobil bekas.</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Prediksi Harga Mobil | Machine Learning - Random Forest Regression
    <br>
    Dataset OLX 2019 • Estimasi, bukan harga pasar real-time.
</div>
""", unsafe_allow_html=True)
