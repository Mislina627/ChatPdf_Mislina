import streamlit as st
import os
import time
import json
import google.generativeai as genai
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. AYARLAR
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

st.set_page_config(page_title="Akıllı Asistan", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .stChatInput {border-radius: 20px;}
    .stButton>button {width: 100%; border-radius: 10px; font-weight: bold;}
    h1 {color: #FF4B4B;}
</style>
""", unsafe_allow_html=True)

USER_DB_FILE = "users.json"

# --- MÜHENDİSLİK ÇÖZÜMÜ: Document SINIFINI KENDİMİZ YAZIYORUZ ---
# Dışarıdan import etmek yerine, basitçe kendimiz tanımladık.
# Artık "ModuleNotFoundError" vermesi imkansız.
class Document:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata if metadata is not None else {}

# 2. VERİTABANI İŞLEMLERİ

def load_users():
    if not os.path.exists(USER_DB_FILE):
        return {"admin": {"password": "1234", "key": "1234", "email": "admin@chatpdf.com"}} 
    try:
        with open(USER_DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}

def save_user(username, password, key, email):
    users = load_users()
    users[username] = {"password": password, "key": key, "email": email}
    with open(USER_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=4)

def update_password(username, new_password):
    users = load_users()
    if username in users:
        users[username]["password"] = new_password
        with open(USER_DB_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=4)
        return True
    return False

# 3. YAPAY ZEKA FONKSİYONLARI

def get_pdf_documents(pdf_docs):
    documents = []
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for i, page in enumerate(pdf_reader.pages):
            text = page.extract_text()
            if text:
                # Kendi yazdığımız Document sınıfını kullanıyoruz
                doc = Document(page_content=text, metadata={"page": i + 1, "source": pdf.name})
                documents.append(doc)
    return documents

def get_chunks_with_metadata(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return chunks

def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(text_chunks, embedding=embeddings)
    return vector_store

def get_gemini_response(question, vector_store):
    docs = vector_store.similarity_search(question, k=3)
    
    context_text = ""
    for doc in docs:
        # metadata içinden sayfa numarasını çekiyoruz
        page_num = doc.metadata.get("page", "Bilinmiyor")
        source_name = doc.metadata.get("source", "PDF")
        context_text += f"[Kaynak: {source_name} - Sayfa {page_num}]:\n{doc.page_content}\n\n"

    prompt = f"""
    Sen akademik bir asistansın. 
    Aşağıdaki bağlamda kaynaklar [Kaynak: Dosya - Sayfa X] şeklinde belirtilmiştir.
    Soruyu cevaplarken bilgiyi hangi sayfadan aldığını parantez içinde belirt.
    
    Bağlam:
    {context_text}
    
    Soru:
    {question}
    
    Cevap:
    """
    model = genai.GenerativeModel('gemini-2.5-flash')
    response = model.generate_content(prompt)
    return response.text

# 4. EKRANLAR

def giris_ekrani():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.header("🔐 Güvenli Sistem Girişi")
        tab1, tab2, tab3 = st.tabs(["Giriş Yap", "Yeni Kayıt", "Şifremi Unuttum"])
        
        with tab1:
            kullanici_adi = st.text_input("Kullanıcı Adı", key="login_user")
            sifre = st.text_input("Şifre", type="password", key="login_pass")
            if st.button("Giriş Yap"):
                clean_user = kullanici_adi.strip()
                clean_pass = sifre.strip()
                users = load_users()
                if clean_user in users and users[clean_user]["password"] == clean_pass:
                    st.success(f"Hoş geldin {clean_user}! 🚀")
                    time.sleep(1)
                    st.session_state.logged_in = True
                    st.session_state.username = clean_user
                    st.rerun()
                else:
                    st.error("Hatalı giriş!")

        with tab2:
            new_user = st.text_input("Kullanıcı Adı", key="reg_user")
            new_email = st.text_input("E-posta", key="reg_email")
            new_pass = st.text_input("Şifre", type="password", key="reg_pass")
            recovery_key = st.text_input("Kurtarma Anahtarı", type="password", key="reg_key")
            if st.button("Kaydı Tamamla"):
                c_user = new_user.strip()
                c_email = new_email.strip()
                c_pass = new_pass.strip()
                c_key = recovery_key.strip()
                users = load_users()
                if c_user == "" or c_pass == "":
                    st.warning("Boş alan bırakmayın.")
                elif c_user in users:
                    st.warning("Bu kullanıcı alınmış.")
                else:
                    save_user(c_user, c_pass, c_key, c_email)
                    st.success("Kayıt Başarılı!")

        with tab3:
            r_user = st.text_input("Kullanıcı Adı", key="reset_user")
            r_email = st.text_input("E-posta", key="reset_email")
            r_key = st.text_input("Kurtarma Anahtarı", type="password", key="reset_key")
            n_pass = st.text_input("Yeni Şifre", type="password", key="reset_new")
            if st.button("Sıfırla"):
                users = load_users()
                user = r_user.strip()
                if user in users and users[user].get("key") == r_key.strip() and users[user].get("email") == r_email.strip():
                    update_password(user, n_pass.strip())
                    st.success("Şifre güncellendi!")
                else:
                    st.error("Bilgiler hatalı.")

def ana_uygulama():
    with st.sidebar:
        st.info(f"👤 **{st.session_state.username}**")
        st.divider()
        st.subheader("📂 Döküman Yükle")
        pdf_docs = st.file_uploader("PDF Seç", accept_multiple_files=True)
        
        if st.button("Analiz Et", type="primary"):
            if pdf_docs:
                with st.spinner("İndeksleniyor..."):
                    documents = get_pdf_documents(pdf_docs)
                    text_chunks = get_chunks_with_metadata(documents)
                    st.session_state.vector_store = get_vector_store(text_chunks)
                    st.success(f"Tamamlandı! {len(documents)} sayfa.")
        
        st.divider()
        if st.button("Çıkış Yap"):
            st.session_state.logged_in = False
            st.rerun()

    st.title("🤖 ChatPDF Pro (Akademik Mod)")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Sorunuzu buraya yazın..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        if "vector_store" in st.session_state:
            with st.spinner("Kaynaklar taranıyor..."):
                cevap = get_gemini_response(prompt, st.session_state.vector_store)
                with st.chat_message("assistant"):
                    st.markdown(cevap)
                st.session_state.messages.append({"role": "assistant", "content": cevap})
        else:
            st.error("Lütfen PDF yükleyin.")

if __name__ == "__main__":
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if st.session_state.logged_in:
        ana_uygulama()
    else:
        giris_ekrani()