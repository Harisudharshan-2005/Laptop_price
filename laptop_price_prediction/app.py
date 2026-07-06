import os
import joblib
import pandas as pd
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Light gradient background */
.stApp {
    background: linear-gradient(135deg, #e0f7f4, #fef9f0, #e8f4fd);
    color: #1a1a2e;
}

/* Hero card */
.hero-card {
    background: rgba(255,255,255,0.85);
    border: 1px solid rgba(0,180,160,0.25);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(12px);
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,180,160,0.10);
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00b4a0, #f97316);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}

.hero-sub {
    color: #6b7280;
    font-size: 1rem;
    margin: 0;
}

/* Section label */
.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #00897b;
    margin-bottom: 0.8rem;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, rgba(0,180,160,0.12), rgba(249,115,22,0.10));
    border: 1.5px solid rgba(0,180,160,0.35);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
    animation: fadeIn 0.5s ease;
    box-shadow: 0 6px 24px rgba(0,180,160,0.10);
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

.price-label {
    font-size: 0.9rem;
    color: #6b7280;
    margin-bottom: 0.4rem;
}

.price-value {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00897b, #f97316);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.price-note {
    font-size: 0.8rem;
    color: #9ca3af;
    margin-top: 0.3rem;
}

/* Selectbox styling */
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.9) !important;
    border: 1px solid rgba(0,180,160,0.3) !important;
    border-radius: 10px !important;
    color: #1a1a2e !important;
}

/* Button */
div.stButton > button {
    width: 100%;
    padding: 0.75rem;
    background: linear-gradient(90deg, #00897b, #f97316);
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 1.05rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.15s;
    letter-spacing: 0.03em;
    box-shadow: 0 4px 14px rgba(0,180,160,0.25);
}

div.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-2px);
}

/* Spec badge row */
.spec-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin-top: 1rem;
}

.spec-badge {
    background: rgba(0,180,160,0.10);
    border: 1px solid rgba(0,180,160,0.25);
    border-radius: 20px;
    padding: 0.25rem 0.8rem;
    font-size: 0.78rem;
    color: #00695c;
    font-weight: 500;
}

hr { border-color: rgba(0,180,160,0.15); }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    data = joblib.load(os.path.join(script_dir, "model.pkl"))
    return data["model"], data["encoders"]

model, encoders = load_model()

# ── Helper ────────────────────────────────────────────────────────────────────
def encode(col, value):
    return int(encoders[col].transform([value])[0])

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-card">
    <div class="hero-title">💻 Laptop Price Predictor</div>
    <p class="hero-sub">Enter your laptop specs below and get an instant price estimate powered by ML</p>
</div>
""", unsafe_allow_html=True)

# ── Form ──────────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-label">🏷️ Brand</div>', unsafe_allow_html=True)
    brand = st.selectbox("Brand", options=list(encoders["Brand"].classes_), label_visibility="collapsed", key="brand")

    st.markdown('<div class="section-label">⚙️ Processor</div>', unsafe_allow_html=True)
    processor = st.selectbox("Processor", options=list(encoders["Processor"].classes_), label_visibility="collapsed", key="proc")

    st.markdown('<div class="section-label">🖥️ GPU</div>', unsafe_allow_html=True)
    gpu = st.selectbox("GPU", options=list(encoders["GPU"].classes_), label_visibility="collapsed", key="gpu")

    st.markdown('<div class="section-label">🖱️ Operating System</div>', unsafe_allow_html=True)
    os_choice = st.selectbox("OS", options=list(encoders["OperatingSystem"].classes_), label_visibility="collapsed", key="os")

with col2:
    st.markdown('<div class="section-label">🧠 RAM (GB)</div>', unsafe_allow_html=True)
    ram = st.selectbox("RAM", options=[4, 8, 16, 32], index=1, label_visibility="collapsed", key="ram")

    st.markdown('<div class="section-label">⚡ SSD (GB)</div>', unsafe_allow_html=True)
    ssd = st.selectbox("SSD", options=[0, 128, 256, 512, 1000], index=3, label_visibility="collapsed", key="ssd")

    st.markdown('<div class="section-label">💾 HDD (GB)</div>', unsafe_allow_html=True)
    hdd = st.selectbox("HDD", options=[0, 500, 1000], index=0, label_visibility="collapsed", key="hdd")

    st.markdown('<div class="section-label">⚖️ Weight (kg)</div>', unsafe_allow_html=True)
    weight = st.slider("Weight", min_value=1.0, max_value=3.5, value=1.6, step=0.1, label_visibility="collapsed", key="weight")

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔮 Predict Price"):
    brand_enc = encode("Brand", brand)
    proc_enc  = encode("Processor", processor)
    gpu_enc   = encode("GPU", gpu)
    os_enc    = encode("OperatingSystem", os_choice)

    input_df = pd.DataFrame(
        [[brand_enc, proc_enc, ram, ssd, hdd, gpu_enc, weight, os_enc]],
        columns=["Brand", "Processor", "RAM", "SSD", "HDD", "GPU", "Weight", "OperatingSystem"]
    )

    predicted_price = model.predict(input_df)[0]

    badges = (
        f'<span class="spec-badge">🏷️ {brand}</span>'
        f'<span class="spec-badge">⚙️ {processor}</span>'
        f'<span class="spec-badge">🧠 {ram}GB RAM</span>'
        f'<span class="spec-badge">⚡ {ssd}GB SSD</span>'
        f'<span class="spec-badge">💾 {hdd}GB HDD</span>'
        f'<span class="spec-badge">🖥️ {gpu}</span>'
        f'<span class="spec-badge">⚖️ {weight}kg</span>'
        f'<span class="spec-badge">🖱️ {os_choice}</span>'
    )

    st.markdown(f"""
    <div class="result-card">
        <div class="price-label">Estimated Market Price</div>
        <div class="price-value">₹{predicted_price:,.0f}</div>
        <div class="price-note">Based on RandomForest ML model trained on real laptop data</div>
        <div class="spec-badges">{badges}</div>
    </div>
    """, unsafe_allow_html=True)
