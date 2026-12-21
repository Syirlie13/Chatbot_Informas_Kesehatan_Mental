import streamlit as st
import json
import pickle
import os
import numpy as np
import tensorflow as tf
import warnings

# Matikan warning TensorFlow & oneDNN biar terminal bersih
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ==========================================
# 1. KONFIGURASI HALAMAN WEB
# ==========================================
st.set_page_config(
    page_title="Chatbot Kesehatan Mental",
    layout="centered"
)

st.markdown("""
<style>
    /* Warna background utama yang lembut */
    .stApp {
        background-color: #f4f7fb;
    }
    
    /* Header hero */
    .hero-box {
        background: linear-gradient(135deg, #4f8bf9 0%, #6a5acd 100%);
        padding: 24px 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 14px rgba(79, 139, 249, 0.25);
    }
    .hero-box h1 {
        margin: 0;
        font-size: 28px;
        font-weight: 700;
    }
    .hero-box p {
        margin-top: 8px;
        margin-bottom: 0;
        font-size: 15px;
        opacity: 0.95;
    }
    
    /* Bubble chat */
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    
    /* Disclaimer box */
    .disclaimer-box {
        background-color: #fff8e6;
        border-left: 5px solid #f5a623;
        padding: 12px 16px;
        border-radius: 8px;
        font-size: 14px;
        color: #5c4400;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD MODEL & DATA (dengan error handling)
# ==========================================

# Daftar file yang WAJIB ada
REQUIRED_FILES = {
    'model_mental_health.keras': 'Model Neural Network (.keras)',
    'tfidf_vectorizer.pkl': 'TF-IDF Vectorizer (.pkl)',
    'label_encoder.pkl': 'Label Encoder (.pkl)',
    'data_intents.json': 'Dataset Intents (.json)'
}

def check_required_files():
    """Cek apakah semua file yang dibutuhkan ada di folder."""
    missing = []
    for filename, description in REQUIRED_FILES.items():
        if not os.path.exists(filename):
            missing.append((filename, description))
    return missing

@st.cache_resource(show_spinner="Sedang memuat model AI...")
def load_models():
    """Load semua model dan data. Return (model, vectorizer, label_encoder, data, missing_files)."""
    # Cek file dulu sebelum load
    missing = check_required_files()
    if missing:
        return None, None, None, None, missing
    
    try:
        model = tf.keras.models.load_model('model_mental_health.keras')
        
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
            
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
            
        with open('data_intents.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Validasi struktur JSON
        if 'intents' not in data:
            return None, None, None, None, [('data_intents.json', 'File JSON tidak memiliki key "intents"')]
        
        return model, vectorizer, label_encoder, data, []
        
    except Exception as e:
        return None, None, None, None, [('Error', f'Gagal memuat file: {str(e)}')]

# Eksekusi fungsi load
model, vectorizer, label_encoder, data, missing_files = load_models()

# ==========================================
# 3. TAMPILAN ERROR JIKA FILE HILANG
# ==========================================
if missing_files:
    st.error("⚠️ **File yang dibutuhkan tidak ditemukan!**")
    st.write("Aplikasi tidak bisa berjalan karena file berikut tidak ada di folder project:")
    for filename, description in missing_files:
        st.warning(f"📄 **{filename}** — {description}")
    
    st.divider()
    st.info("""
    **Cara memperbaiki:**
    1. Pastikan file-file di atas berada di folder yang **sama** dengan `app.py`
    2. Jika deploy ke GitHub, pastikan file `.keras` dan `.pkl` sudah di-upload (jangan di-`.gitignore`)
    3. Refresh halaman setelah file ditambahkan
    """)
    st.stop()  # ⛔ Stop eksekusi di sini, gak crash

# Buat kamus untuk mempermudah pencarian jawaban berdasarkan tag
intents_dict = {intent['tag']: intent['responses'] for intent in data['intents']}

# ==========================================
# 4. TAMPILAN UI (USER INTERFACE)
# ==========================================
st.title("🔬 Chatbot Informasi Kesehatan Mental")
st.write("Halo! Saya adalah asisten virtual. Silakan tanya seputar edukasi kesehatan mental. Perlu diingat, saya **bukan pengganti psikolog atau psikiater**.")

# Sidebar info
with st.sidebar:
    st.header("ℹ️ Tentang Chatbot")
    st.write("Chatbot ini menggunakan:")
    st.markdown("- **Neural Network** (TensorFlow)")
    st.markdown("- **TF-IDF Vectorizer**")
    st.markdown("- **Label Encoder**")
    st.divider()
    st.caption("Dibuat untuk edukasi kesehatan mental")

# Menyimpan riwayat chat di session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tombol clear chat
if st.sidebar.button("🗑️ Hapus Riwayat Chat"):
    st.session_state.messages = []
    st.rerun()

# Menampilkan riwayat chat sebelumnya
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# 5. LOGIKA CHATBOT (INPUT USER & NLP)
# ==========================================
if prompt := st.chat_input("Ketik pesanmu di sini..."):
    
    # Tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- PROSES NLP (dengan error handling) ---
    try:
        # 1. Ubah teks user ke TF-IDF
        input_vec = vectorizer.transform([prompt]).toarray()
        
        # 2. Prediksi pakai Neural Network
        res = model.predict(input_vec, verbose=0)[0]
        
        # 3. Ambil probabilitas tertinggi
        best_class_idx = np.argmax(res)
        probabilitas = float(res[best_class_idx])
        best_tag = label_encoder.inverse_transform([best_class_idx])[0]
        
        # 4. Threshold: Jika AI ragu (di bawah 20%), anggap Fallback
        if probabilitas < 0.20:
            best_tag = 'fallback'
            
        # 5. Ambil respons dari JSON (dengan fallback aman)
        if best_tag in intents_dict and len(intents_dict[best_tag]) > 0:
            response = intents_dict[best_tag][0]
        elif 'fallback' in intents_dict:
            response = intents_dict['fallback'][0]
        else:
            response = "Maaf, saya tidak mengerti pertanyaanmu. Coba tanya dengan kata lain ya."
        
    except Exception as e:
        response = f"⚠️ Terjadi kesalahan saat memproses pesan: {str(e)}"

    # 6. Tampilkan jawaban bot ke layar
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)