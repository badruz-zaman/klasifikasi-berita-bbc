import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import trafilatura
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ──────────────────────────────────────────────
# 1. Konfigurasi Halaman Streamlit
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Berita BBC News",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# 2. Custom CSS (100% Font Consolas & Monospace Murni)
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Reset Seluruh Font Teks ke Consolas (kecuali ikon bawaan Material Symbols Streamlit) ── */
    *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(.material-icons) {
        font-family: 'Consolas', 'Courier New', monospace !important;
    }

    [data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
        font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    }

    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #faf9f7 !important;
        font-family: 'Consolas', 'Courier New', monospace !important;
        color: #222222 !important;
        -webkit-font-smoothing: antialiased;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* ── Sidebar Style (Warm Paper Tone & Consolas) ── */
    [data-testid="stSidebar"] {
        background-color: #f4f1eb !important;
        border-right: 1px solid #e5e0d8 !important;
    }
    [data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(.material-icons) {
        font-family: 'Consolas', 'Courier New', monospace !important;
        color: #222222 !important;
    }

    .block-container {
        padding-top: 3.2rem !important;
        padding-bottom: 4rem !important;
        max-width: 880px !important;
        margin: 0 auto !important;
    }

    /* ── Hero / Page Header ── */
    .hero {
        text-align: center;
        padding: 10px 0 0;
    }
    .hero h1 {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 2.3rem !important;
        font-weight: 700 !important;
        line-height: 1.3 !important;
        color: #111111 !important;
        margin-bottom: 12px !important;
        letter-spacing: -0.01em !important;
    }

    /* ── Divider Garis Tipis ── */
    .divider {
        width: 40px;
        height: 2px;
        background: #bbb;
        margin: 20px auto 24px;
    }

    /* ── Styling Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #e0ddd7;
        margin-bottom: 1.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.92rem !important;
        font-weight: 700 !important;
        color: #555555 !important;
        padding: 0.6rem 1.2rem !important;
        background-color: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: #141425 !important;
        border-bottom: 2px solid #141425 !important;
    }

    /* ── Notice Peringatan Bahasa Inggris ── */
    .lang-warning {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background-color: #f7f6f3;
        border: 1px solid #e5e0d8;
        border-left: 3px solid #888888;
        padding: 0.9rem 1.2rem;
        border-radius: 4px;
        font-size: 0.88rem;
        color: #333333;
        margin-bottom: 1.8rem;
        line-height: 1.5;
    }

    /* ── Box Ringkasan Evaluasi ── */
    .eval-summary-box {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background: #ffffff;
        border: 1px solid #dcd8d0;
        border-left: 4px solid #141425;
        border-radius: 6px;
        padding: 1rem 1.3rem;
        margin-bottom: 1.5rem;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #222222;
    }

    /* ── Styling Input Teks URL Streamlit ── */
    div[data-baseweb="input"] {
        background-color: #ffffff !important;
        border: 1px solid #d5d0c8 !important;
        border-radius: 6px !important;
        color: #111111 !important;
        font-family: 'Consolas', 'Courier New', monospace !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #111111 !important;
    }
    div[data-baseweb="input"] input {
        color: #111111 !important;
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.92rem !important;
    }
    div[data-baseweb="input"] input::placeholder {
        color: #999999 !important;
        font-family: 'Consolas', 'Courier New', monospace !important;
    }

    /* ── Tombol Klasifikasi ── */
    .stButton > button[kind="primary"] {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background-color: #141425 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 700 !important;
        padding: 0.65rem 2rem !important;
        font-size: 0.92rem !important;
        letter-spacing: 0.5px !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #2a2a44 !important;
        color: #ffffff !important;
    }

    /* ── Kotak Artikel yang Diekstrak ── */
    .article-box {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background: #ffffff;
        border: 1px solid #e0ddd7;
        border-radius: 6px;
        padding: 1.4rem 1.6rem;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .article-title {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
        color: #111111 !important;
        margin-bottom: 0.4rem !important;
        line-height: 1.35 !important;
    }
    .article-meta {
        font-size: 0.82rem !important;
        color: #888888 !important;
    }
    .article-meta a {
        color: #555555 !important;
        text-decoration: underline !important;
    }

    /* ── Kartu Hasil Prediksi Kategori ── */
    .card-result {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background: #ffffff;
        border: 1px solid #d5d0c8;
        border-radius: 8px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
    .result-kicker {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.82rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
        color: #777777 !important;
        margin-bottom: 0.8rem !important;
    }
    .result-badge {
        font-family: 'Consolas', 'Courier New', monospace !important;
        display: inline-block !important;
        padding: 0.5rem 2.2rem !important;
        border-radius: 4px !important;
        font-weight: 700 !important;
        font-size: 1.65rem !important;
        letter-spacing: 2px !important;
        color: #ffffff !important;
        background: #141425 !important;
    }
    .result-confidence {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        color: #555555 !important;
        margin-top: 0.9rem !important;
    }
    .result-desc {
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.95rem !important;
        color: #555555 !important;
        margin-top: 0.7rem !important;
        line-height: 1.5 !important;
    }

    /* ── Tabel Probabilitas 5 Kategori (Header 2 Baris, Muat Penuh Tanpa Terpotong) ── */
    .prob-table {
        width: 100%;
        border-collapse: collapse;
        background: #ffffff;
        border: 1px solid #dcd8d0;
        border-radius: 6px;
        overflow: hidden;
        margin: 0.6rem 0 1.6rem;
        font-family: 'Consolas', 'Courier New', monospace !important;
        font-size: 0.85rem;
        table-layout: fixed;
    }
    .prob-table th {
        background: #f4f1eb;
        color: #141425;
        font-weight: 700;
        text-align: center;
        padding: 0.7rem 0.45rem;
        border-bottom: 1px solid #d5d0c8;
        border-right: 1px solid #e8e4dc;
        line-height: 1.35;
        vertical-align: middle;
        word-wrap: break-word;
    }
    .prob-table th:first-child {
        text-align: left;
        padding-left: 0.9rem;
        width: 22%;
    }
    .prob-table th:last-child, .prob-table td:last-child {
        border-right: none;
    }
    .prob-table td {
        padding: 0.6rem 0.6rem;
        border-bottom: 1px solid #efece6;
        border-right: 1px solid #f0ede7;
        color: #222222;
        text-align: right;
        vertical-align: middle;
    }
    .prob-table td:first-child {
        text-align: left;
        padding-left: 0.9rem;
        font-weight: 700;
        color: #111111;
    }
    .prob-table tr:last-child td {
        border-bottom: none;
    }
    .prob-table tr.top-row td {
        background: #f9f8f4;
        font-weight: 700;
        color: #141425;
    }

    /* ── Footer ── */
    .footer-section {
        margin-top: 3.5rem;
        padding-top: 1.8rem;
        border-top: 1px solid #e0ddd7;
        text-align: center;
        font-family: 'Consolas', 'Courier New', monospace !important;
    }
    .footer-note {
        font-size: 0.88rem !important;
        color: #666666 !important;
        margin-bottom: 1.1rem !important;
    }
    .footer-metrics {
        display: flex;
        justify-content: center;
        gap: 14px;
        flex-wrap: wrap;
    }
    .metric-pill {
        font-family: 'Consolas', 'Courier New', monospace !important;
        background: #ffffff;
        border: 1px solid #dcd8d0;
        border-radius: 4px;
        padding: 0.5rem 1.1rem;
        font-size: 0.83rem;
        color: #333333;
    }
    .metric-pill strong {
        color: #111111;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# 3. Load Model & Preprocessor (Cache)
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
if not os.path.exists(MODELS_DIR):
    alt_models = os.path.join(os.path.dirname(BASE_DIR), "aplikasi", "models")
    if os.path.exists(alt_models):
        MODELS_DIR = alt_models

@st.cache_resource
def load_all_artifacts():
    try:
        tfidf = joblib.load(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        mnb = joblib.load(os.path.join(MODELS_DIR, 'mnb_model.joblib'))
        svm = joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib'))
        ensemble = joblib.load(os.path.join(MODELS_DIR, 'ensemble_model.joblib'))
        eval_res = joblib.load(os.path.join(MODELS_DIR, 'evaluation_results.joblib'))
        return tfidf, mnb, svm, ensemble, eval_res
    except Exception:
        return None, None, None, None, None

tfidf, mnb, svm, ensemble, eval_res = load_all_artifacts()

# Inisialisasi NLTK Stopwords & Lemmatizer (aman untuk Streamlit Cloud)
@st.cache_resource
def init_nlp_tools():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("running")
    return stop_words, lemmatizer

stop_words, lemmatizer = init_nlp_tools()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ──────────────────────────────────────────────
# 4. Web Scraping dengan Trafilatura & BeautifulSoup Fallback
# ──────────────────────────────────────────────
def ambil_berita_url(url):
    import requests
    from bs4 import BeautifulSoup

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
    }

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200 and resp.text:
            html_content = resp.text
            teks = trafilatura.extract(html_content)
            meta = trafilatura.extract_metadata(html_content)

            if teks and len(teks.strip()) >= 50:
                judul = meta.title if (meta and meta.title) else "Judul Artikel Berita"
                tanggal = meta.date if (meta and meta.date) else None
                return {"judul": judul, "tanggal": tanggal, "isi": teks, "url": url}, None

            soup = BeautifulSoup(html_content, 'html.parser')
            paragraphs = [p.get_text().strip() for p in soup.find_all('p') if len(p.get_text().strip()) > 25]
            if len(paragraphs) >= 2:
                teks_bs = '\n\n'.join(paragraphs)
                judul_bs = soup.title.string.strip() if soup.title else "Judul Artikel Berita"
                return {"judul": judul_bs, "tanggal": None, "isi": teks_bs, "url": url}, None

        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            teks = trafilatura.extract(downloaded)
            if teks and len(teks.strip()) >= 50:
                meta = trafilatura.extract_metadata(downloaded)
                judul = meta.title if (meta and meta.title) else "Judul Artikel Berita"
                tanggal = meta.date if (meta and meta.date) else None
                return {"judul": judul, "tanggal": tanggal, "isi": teks, "url": url}, None

        return None, "Gagal mengunduh artikel. Pastikan tautan berita aktif dan dapat diakses publik."
    except Exception as e:
        return None, f"Terjadi kendala saat membaca link berita: {e}"

# ──────────────────────────────────────────────
# 5. Sidebar (Urutan Model: Model 1, Model 2, Model 3)
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Pengaturan Model")
    pilihan_model = st.radio(
        "Pilih Model Klasifikasi:",
        [
            "Model 1: Multinomial Naive Bayes (Baseline 1)",
            "Model 2: Linear SVM (Baseline 2)",
            "Model 3: Ensemble Soft Voting (Model Terbaik)"
        ],
        index=2
    )

if "Model 1" in pilihan_model:
    active_key = "mnb"
    active_name = "Model 1: Multinomial Naive Bayes (Baseline 1)"
elif "Model 2" in pilihan_model:
    active_key = "svm"
    active_name = "Model 2: Linear SVM (Baseline 2)"
else:
    active_key = "ensemble"
    active_name = "Model 3: Ensemble Soft Voting (Model Terbaik)"

# ──────────────────────────────────────────────
# 6. Hero Header
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>Klasifikasi Berita BBC News</h1>
    <div class="divider"></div>
</div>
""", unsafe_allow_html=True)

if tfidf is None or ensemble is None:
    st.error("Model klasifikasi belum ditemukan pada direktori `models/`.")
    st.stop()

# ──────────────────────────────────────────────
# 7. Klasifikasi Berita + Probabilitas Semua Kategori
# ──────────────────────────────────────────────
st.markdown("""
<div class="lang-warning">
    <strong>Perhatian:</strong> Sistem klasifikasi ini dilatih menggunakan korpus data berita berbahasa Inggris (BBC News). Pastikan tautan artikel berita yang Anda masukkan merupakan berita yang ditulis dalam bahasa Inggris agar hasil klasifikasi akurat.
</div>
""", unsafe_allow_html=True)

url_input = st.text_input(
    "Masukkan Tautan (URL) Berita:",
    placeholder="https://www.bbc.com/news/articles/..."
)

submit_url = st.button("Klasifikasikan Berita", type="primary")

data_input_siap = None

if submit_url:
    if not url_input.strip():
        st.warning("Silakan masukkan tautan artikel berita terlebih dahulu.")
    else:
        with st.spinner("Mengambil konten berita dari tautan..."):
            artikel, err = ambil_berita_url(url_input.strip())
            if err:
                st.error(err)
            else:
                data_input_siap = artikel

if data_input_siap is not None:
    st.markdown("<div style='height: 1px; background: #e0ddd7; margin: 2rem 0;'></div>", unsafe_allow_html=True)

    meta_info = []
    if data_input_siap.get("tanggal"):
        meta_info.append(f"Tanggal: {data_input_siap['tanggal']}")
    meta_info.append(f"<a href='{data_input_siap['url']}' target='_blank'>Buka Sumber Asli</a>")

    st.markdown(f"""
    <div class="article-box">
        <div class="article-title">{data_input_siap['judul']}</div>
        <div class="article-meta">{' &nbsp;&middot;&nbsp; '.join(meta_info)}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Tampilkan Isi Teks Berita"):
        st.write(data_input_siap['isi'])

    with st.spinner("Memproses klasifikasi berita..."):
        clean_text = preprocess_text(data_input_siap['isi'])
        vec_text = tfidf.transform([clean_text])

        probs_mnb = mnb.predict_proba(vec_text)[0]
        probs_svm = svm.predict_proba(vec_text)[0]
        probs_ens = ensemble.predict_proba(vec_text)[0]
        classes = list(ensemble.classes_)

        if active_key == "mnb":
            active_probs = probs_mnb
        elif active_key == "svm":
            active_probs = probs_svm
        else:
            active_probs = probs_ens

        top_idx = int(np.argmax(active_probs))
        top_cat = classes[top_idx].upper()
        top_conf = active_probs[top_idx] * 100

    cat_desc_map = {
        "BUSINESS": "Artikel ini tergolong ke dalam topik ekonomi, pasar modal, industri, dan keuangan korporasi.",
        "ENTERTAINMENT": "Artikel ini tergolong ke dalam topik perfilman, musik, seni, selebriti, dan hiburan.",
        "POLITICS": "Artikel ini tergolong ke dalam topik pemerintahan, kebijakan publik, diplomasi, dan pemilu.",
        "SPORT": "Artikel ini tergolong ke dalam topik pertandingan olahraga, kompetisi atletik, liga sepak bola, dan kejuaraan.",
        "TECH": "Artikel ini tergolong ke dalam topik teknologi komputer, internet, telekomunikasi, gadget, dan inovasi digital."
    }

    desc_text = cat_desc_map.get(top_cat, "Artikel berhasil diklasifikasikan ke dalam kategori di atas.")

    st.markdown(f"""
    <div class="card-result">
        <div class="result-kicker">HASIL PREDIKSI KATEGORI ({active_name})</div>
        <div style="margin: 0.6rem 0;"><span class="result-badge">{top_cat}</span></div>
        <div class="result-confidence">Predicted Probability: {top_conf:.2f}%</div>
        <div class="result-desc">{desc_text}</div>
    </div>
    """, unsafe_allow_html=True)

    # Tabel Probabilitas Lengkap Semua 5 Kategori (Header 2 Baris, Semua Kolom Muat Penuh)
    st.markdown("#### Skor Probabilitas Semua 5 Kategori")
    df_prob_all = pd.DataFrame({
        'Kategori': [c.upper() for c in classes],
        'Model Aktif (%)': [p * 100 for p in active_probs],
        'MNB - Baseline 1 (%)': [p * 100 for p in probs_mnb],
        'Linear SVM - Baseline 2 (%)': [p * 100 for p in probs_svm],
        'Ensemble Soft Voting (%)': [p * 100 for p in probs_ens],
    }).sort_values(by='Model Aktif (%)', ascending=False).reset_index(drop=True)

    rows_html = ""
    for idx_row, row in df_prob_all.iterrows():
        row_cls = " class='top-row'" if idx_row == 0 else ""
        rows_html += (
            f"<tr{row_cls}>"
            f"<td>{row['Kategori']}</td>"
            f"<td>{row['Model Aktif (%)']:.2f}%</td>"
            f"<td>{row['MNB - Baseline 1 (%)']:.2f}%</td>"
            f"<td>{row['Linear SVM - Baseline 2 (%)']:.2f}%</td>"
            f"<td>{row['Ensemble Soft Voting (%)']:.2f}%</td>"
            f"</tr>"
        )

    table_html = f"""
    <table class="prob-table">
        <thead>
            <tr>
                <th>Kategori</th>
                <th>Model Aktif<br>(%)</th>
                <th>MNB -<br>Baseline 1 (%)</th>
                <th>Linear SVM -<br>Baseline 2 (%)</th>
                <th>Ensemble Soft<br>Voting (%)</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("#### Grafik Distribusi Probabilitas Kategori")
    df_chart = pd.DataFrame({
        'Kategori': [c.upper() for c in classes],
        'Probabilitas (%)': active_probs * 100
    }).sort_values(by='Probabilitas (%)', ascending=False)

    st.bar_chart(df_chart.set_index('Kategori'))

# ──────────────────────────────────────────────
# 8. Footer (Acuan Akurasi Keseluruhan 3 Model)
# ──────────────────────────────────────────────
acc_mnb_txt = f"{eval_res['accuracy']['mnb']*100:.2f}%".replace('.', ',') if eval_res else "98,12%"
acc_svm_txt = f"{eval_res['accuracy']['svm']*100:.2f}%".replace('.', ',') if eval_res else "96,95%"
acc_ens_txt = f"{eval_res['accuracy']['ensemble']*100:.2f}%".replace('.', ',') if eval_res else "98,12%"

st.markdown(f"""
<div class="footer-section">
    <div class="footer-note">Berikut acuan akurasi keseluruhan model pada 426 data uji BBC News:</div>
    <div class="footer-metrics">
        <div class="metric-pill">Model 1 - MNB (Baseline 1): <strong>{acc_mnb_txt}</strong></div>
        <div class="metric-pill">Model 2 - Linear SVM (Baseline 2): <strong>{acc_svm_txt}</strong></div>
        <div class="metric-pill">Model 3 - Ensemble Soft Voting (Terbaik): <strong>{acc_ens_txt}</strong></div>
    </div>
</div>
""", unsafe_allow_html=True)
