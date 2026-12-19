import streamlit as st
import json
import pickle
import numpy as np
import tensorflow as tf
import warnings

# Mengabaikan pesan warning TensorFlow agar terminal terlihat bersih
warnings.filterwarnings('ignore')

# ==========================================
# 1. KONFIGURASI HALAMAN WEB
# ==========================================
st.set_page_config(page_title="Chatbot Kesehatan Mental", page_icon="")

# ==========================================
# 2. LOAD MODEL & DATA
# ==========================================
@st.cache_resource # Agar tidak meload model berulang kali saat web di-refresh
def load_models():
    # Memuat model Neural Network (.keras)
    model = tf.keras.models.load_model('model_mental_health.keras')
    
    # Memuat TF-IDF Vectorizer (.pkl)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
        
    # Memuat Label Encoder (.pkl)
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
        
    # Memuat Dataset JSON
    with open('data_intents.json', 'r') as f:
        data = json.load(f)
        
    return model, vectorizer, label_encoder, data

# Eksekusi fungsi load
model, vectorizer, label_encoder, data = load_models()

# Buat kamus untuk mempermudah pencarian jawaban berdasarkan tag
intents_dict = {intent['tag']: intent['responses'] for intent in data['intents']}

# ==========================================
# 3. TAMPILAN UI (USER INTERFACE)
# ==========================================
st.title("Chatbot Informasi Kesehatan Mental")
st.write("Halo! Saya adalah asisten virtual. Silakan tanya seputar edukasi kesehatan mental. Perlu diingat, saya bukan pengganti psikolog atau psikiater.")

# Menyimpan riwayat chat di session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Menampilkan riwayat chat sebelumnya
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# 4. LOGIKA CHATBOT (INPUT USER & NLP)
# ==========================================
# Kotak input chat di bagian bawah
if prompt := st.chat_input("Ketik pesanmu di sini..."):
    
    # Tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- PROSES NLP ---
    # 1. Ubah teks user ke TF-IDF
    input_vec = vectorizer.transform([prompt]).toarray()
    
    # 2. Prediksi pakai Neural Network
    res = model.predict(input_vec, verbose=0)[0]
    
    # 3. Ambil probabilitas tertinggi
    best_class_idx = np.argmax(res)
    probabilitas = res[best_class_idx]
    best_tag = label_encoder.inverse_transform([best_class_idx])[0]
    
    # 4. Threshold: Jika AI ragu (di bawah 20%), anggap Fallback
    if probabilitas < 0.20:
        best_tag = 'fallback'
        
    # 5. Ambil respons dari JSON
    response = intents_dict[best_tag][0]

    # 6. Tampilkan jawaban bot ke layar
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)