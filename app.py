import streamlit as st
import joblib
import numpy as np

# --- FUNGSI UNTUK MEMUAT MODEL (dengan caching) ---
# Decorator ini memastikan model hanya dimuat sekali, membuat aplikasi lebih cepat
@st.cache_resource
def load_models():
    """Memuat semua model yang telah disimpan."""
    model = joblib.load('knn_model_optimal.joblib')
    scaler_x = joblib.load('scaler_X.joblib')
    scaler_y = joblib.load('scaler_y.joblib')
    return model, scaler_x, scaler_y

# --- FUNGSI UNTUK KONVERSI NO2 KE AQI ---
def convert_no2_to_aqi(no2_value):
    """
    Mengubah nilai prediksi NO2 menjadi skala AQI (0-300) dan memberikan status.
    Catatan: Breakpoint ini adalah contoh berdasarkan skala nilai prediksi Anda.
    Anda mungkin perlu menyesuaikannya agar lebih akurat sesuai standar lokal.
    """
    # Skala Konsentrasi NO2 (contoh berdasarkan data Anda)
    # Anda bisa mendapatkan rentang ini dari scaler_y.data_min_ dan scaler_y.data_max_
    no2_min = 0.000005 
    no2_max = 0.000045 

    # Skala AQI
    aqi_min = 0
    aqi_max = 300
    
    # Lakukan konversi linear sederhana
    aqi_value = ((no2_value - no2_min) / (no2_max - no2_min)) * (aqi_max - aqi_min) + aqi_min
    
    # Pastikan nilai AQI tidak di luar rentang 0-300
    aqi_value = max(0, min(300, aqi_value))
    
    # Tentukan status dan warna berdasarkan nilai AQI
    if 0 <= aqi_value <= 50:
        status = "Baik"
        color = "green"
        description = "Kualitas udara sangat baik, tidak ada risiko kesehatan."
    elif 51 <= aqi_value <= 100:
        status = "Sedang"
        color = "yellow"
        description = "Kualitas udara dapat diterima. Mungkin ada risiko kesehatan bagi sebagian kecil orang yang sangat sensitif."
    elif 101 <= aqi_value <= 150:
        status = "Tidak Sehat bagi Kelompok Sensitif"
        color = "orange"
        description = "Orang dengan penyakit paru-paru, orang tua, dan anak-anak berisiko mengalami masalah kesehatan."
    elif 151 <= aqi_value <= 200:
        status = "Tidak Sehat"
        color = "red"
        description = "Setiap orang mungkin mulai mengalami efek kesehatan; kelompok sensitif mungkin mengalami efek yang lebih serius."
    elif 201 <= aqi_value <= 300:
        status = "Sangat Tidak Sehat"
        color = "purple"
        description = "Peringatan kesehatan darurat. Seluruh populasi lebih mungkin terpengaruh."
    else:
        status = "Berbahaya"
        color = "maroon"
        description = "Peringatan kesehatan: setiap orang mungkin mengalami efek kesehatan yang lebih serius."

    return int(aqi_value), status, color, description


# --- MEMUAT MODEL ---
# Panggil fungsi untuk memuat model-model
try:
    model, scaler_x, scaler_y = load_models()
except FileNotFoundError:
    st.error("Error: Salah satu atau lebih file model (.joblib) tidak ditemukan. Pastikan file berada di direktori yang sama.")
    st.stop()


# --- ANTARMUKA PENGGUNA STREAMLIT ---

# Judul Aplikasi
st.title("☁️ Prediksi Kualitas Udara (NO2) untuk Besok")
st.write("Aplikasi ini memprediksi Indeks Kualitas Udara (AQI) untuk keesokan hari berdasarkan data konsentrasi NO2 dari 3 hari terakhir.")

# Membuat kolom untuk input
col1, col2, col3 = st.columns(3)

with col1:
    # Input hari ke-1 (t-3)
    input1 = st.number_input(
        "Nilai NO2 3 Hari Lalu (t-3)", 
        min_value=0.0, 
        format="%.8f", 
        help="Masukkan nilai konsentrasi NO2 dari 3 hari yang lalu."
    )

with col2:
    # Input hari ke-2 (t-2)
    input2 = st.number_input(
        "Nilai NO2 2 Hari Lalu (t-2)", 
        min_value=0.0, 
        format="%.8f", 
        help="Masukkan nilai konsentrasi NO2 dari 2 hari yang lalu."
    )

with col3:
    # Input hari ke-3 (t-1)
    input3 = st.number_input(
        "Nilai NO2 Kemarin (t-1)", 
        min_value=0.0, 
        format="%.8f", 
        help="Masukkan nilai konsentrasi NO2 dari hari kemarin."
    )

# Tombol untuk melakukan prediksi
if st.button("🔮 Prediksi Sekarang!"):
    if input1 > 0 and input2 > 0 and input3 > 0:
        # 1. Ubah input menjadi format array numpy yang sesuai
        input_data = np.array([[input1, input2, input3]])
        
        # 2. Normalisasi input menggunakan scaler_X
        input_scaled = scaler_x.transform(input_data)
        
        # 3. Lakukan prediksi dengan model KNN
        prediction_scaled = model.predict(input_scaled)
        
        # 4. Denormalisasi hasil prediksi menggunakan scaler_y
        final_prediction = scaler_y.inverse_transform(prediction_scaled.reshape(-1, 1))
        
        # Ambil nilai tunggal dari hasil prediksi
        predicted_no2 = final_prediction[0][0]
        
        # 5. Konversi nilai prediksi ke AQI
        aqi_value, status, color, description = convert_no2_to_aqi(predicted_no2)
        
        # Tampilkan hasil dengan gaya
        st.subheader("📈 Hasil Prediksi Kualitas Udara untuk Besok")
        
        if color == "green":
            st.success(f"**Status: {status}**")
        elif color == "yellow" or color == "orange":
            st.warning(f"**Status: {status}**")
        else:
            st.error(f"**Status: {status}**")
        
        st.metric(label="Indeks Kualitas Udara (AQI)", value=aqi_value)
        st.info(f"**Deskripsi:** {description}")
        st.caption(f"Nilai prediksi NO2 mentah: {predicted_no2:.8f}")

    else:
        st.warning("Mohon masukkan nilai yang valid (lebih besar dari nol) untuk ketiga hari.")