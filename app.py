import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set halaman Streamlit
st.set_page_config(
    page_title="Prediksi Nilai Ujian Siswa",
    page_icon="🎓",
    layout="centered"
)

# Load model yang telah kita simpan sebelumnya
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")

st.title("🎓 Aplikasi Prediksi Nilai Ujian Siswa")
st.write("Masukkan indikator belajar di bawah ini untuk mengestimasi nilai ujian (Exam Score).")

# Membuat form input data
with st.form("student_data_form"):
    st.subheader("📚 Faktor Akademik & Kebiasaan Belajar")

    hours_studied = st.slider("Jam Belajar per Minggu (Hours Studied)", 0, 50, 20)
    attendance = st.slider("Persentase Kehadiran (Attendance %)", 0, 100, 90)
    previous_scores = st.slider("Nilai Ujian Sebelumnya (Previous Scores)", 0, 100, 75)
    tutoring_sessions = st.number_input("Jumlah Sesi Bimbingan Belajar", min_value=0, max_value=20, value=2)
    sleep_hours = st.slider("Rata-rata Jam Tidur per Hari", 1, 12, 7)
    physical_activity = st.slider("Aktivitas Fisik per Minggu (Jam)", 0, 20, 3)

    st.subheader("👥 Faktor Pendukung & Lingkungan")

    parental_involvement = st.selectbox("Keterlibatan Orang Tua", ["Low", "Medium", "High"])
    access_to_resources = st.selectbox("Akses Sumber Belajar", ["Low", "Medium", "High"])
    motivation_level = st.selectbox("Tingkat Motivasi Siswa", ["Low", "Medium", "High"])
    teacher_quality = st.selectbox("Kualitas Pengajar", ["Low", "Medium", "High"])
    family_income = st.selectbox("Tingkat Pendapatan Keluarga", ["Low", "Medium", "High"])
    peer_influence = st.selectbox("Pengaruh Teman Sebaya", ["Negative", "Neutral", "Positive"])

    # Sisa Fitur Categorical
    extracurricular = st.selectbox("Mengikuti Ekstrakurikuler?", ["No", "Yes"])
    internet_access = st.selectbox("Memiliki Akses Internet?", ["No", "Yes"])
    school_type = st.selectbox("Tipe Sekolah", ["Public", "Private"])
    learning_disabilities = st.selectbox("Memiliki Kendala Belajar?", ["No", "Yes"])
    parental_education = st.selectbox("Pendidikan Terakhir Orang Tua", ["High School", "Associate's Degree", "Bachelor's Degree", "Some College", "Master's Degree"])
    distance = st.selectbox("Jarak Rumah ke Sekolah", ["Near", "Moderate", "Far"])
    gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])

    submit_button = st.form_submit_button(label="Prediksi Nilai")

if submit_button:
    # Membuat dataframe input untuk model
    input_data = pd.DataFrame({
        'Hours_Studied': [hours_studied],
        'Attendance': [attendance],
        'Parental_Involvement': [parental_involvement],
        'Access_to_Resources': [access_to_resources],
        'Extracurricular_Activities': [extracurricular],
        'Sleep_Hours': [sleep_hours],
        'Previous_Scores': [previous_scores],
        'Motivation_Level': [motivation_level],
        'Internet_Access': [internet_access],
        'Tutoring_Sessions': [tutoring_sessions],
        'Family_Income': [family_income],
        'Teacher_Quality': [teacher_quality],
        'School_Type': [school_type],
        'Peer_Influence': [peer_influence],
        'Physical_Activity': [physical_activity],
        'Learning_Disabilities': [learning_disabilities],
        'Parental_Education_Level': [parental_education],
        'Distance_from_Home': [distance],
        'Gender': [gender]
    })

    # Prediksi menggunakan model pipeline terbaik
    prediction = model.predict(input_data)[0]

    # Batasi nilai prediksi di rentang rasional (contoh: 0 - 100)
    final_score = np.clip(prediction, 0, 100)

    st.success(f"🎯 Estimasi Nilai Ujian Siswa: **{final_score:.2f}** / 100")
