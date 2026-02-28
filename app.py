# ==========================================
# SPAM EMAIL CLASSIFIER - PREMIUM AI UI
# ==========================================

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ------------------------------------------
# Page Config
# ------------------------------------------
st.set_page_config(
    page_title="Spam Classifier AI",
    page_icon="🚀",
    layout="centered"
)

# ------------------------------------------
# Premium Modern CSS
# ------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

/* Background */
.stApp {
    background: radial-gradient(circle at top left, #141e30, #0c0f1a 70%);
    color: white;
}

/* Main Card */
.main-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(25px);
    padding: 50px;
    border-radius: 25px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.7);
    transition: 0.4s ease;
}

/* Headings */
h1 {
    font-weight: 700 !important;
    letter-spacing: 1px;
}

p {
    color: rgba(255,255,255,0.6) !important;
}

/* TEXT AREA FIXED */
textarea {
    background: #111827 !important;
    color: #ffffff !important;
    border-radius: 15px !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    padding: 18px !important;
    font-size: 16px !important;
}

/* Placeholder color */
textarea::placeholder {
    color: rgba(255,255,255,0.4) !important;
}

/* Focus effect */
textarea:focus {
    border: 1px solid #00f5ff !important;
    box-shadow: 0 0 20px rgba(0,245,255,0.6) !important;
}

/* Button */
.stButton>button {
    background: linear-gradient(135deg, #00c6ff, #0072ff);
    border: none;
    border-radius: 30px;
    height: 3.2em;
    width: 100%;
    font-weight: 600;
    font-size: 16px;
    transition: all 0.3s ease;
}

/* 3D Hover */
.stButton>button:hover {
    transform: translateY(-4px) scale(1.02);
    box-shadow: 0 15px 30px rgba(0, 198, 255, 0.6);
}

/* Result Box */
.result-box {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 22px;
    font-weight: 600;
    margin-top: 25px;
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(20px);
}

/* Progress bar smoother */
.stProgress > div > div {
    background: linear-gradient(90deg, #00f5ff, #0072ff);
}

/* Footer */
.footer {
    text-align: center;
    color: rgba(255,255,255,0.4);
    margin-top: 60px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------
# Load Data
# ------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("spam.csv", sep="\t", encoding="latin-1")
    data.columns = ["label", "message"]
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data

data = load_data()

X = data["message"]
y = data["label"]

vectorizer = CountVectorizer(stop_words="english")
X_counts = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_counts, y)

# ------------------------------------------
# UI Layout
# ------------------------------------------

st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;'>🚀 AI Spam Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Next Generation Smart Email Security</p>", unsafe_allow_html=True)

st.markdown("---")

user_input = st.text_area("Enter your message below:", height=150)

if st.button("Analyze Message"):

    if user_input.strip() != "":

        message_vector = vectorizer.transform([user_input])
        prediction = model.predict(message_vector)[0]
        probability = model.predict_proba(message_vector)[0]

        st.markdown("---")

        if prediction == 1:
            confidence = probability[1] * 100
            st.markdown(f"""
            <div class="result-box" style="color:#ff4b6e;">
            🚨 SPAM DETECTED<br><br>
            Confidence: {round(confidence,2)}%
            </div>
            """, unsafe_allow_html=True)

            # Live Spam Meter
            st.progress(int(confidence))

        else:
            confidence = probability[0] * 100
            st.markdown(f"""
            <div class="result-box" style="color:#00ff9d;">
            ✅ SAFE MESSAGE<br><br>
            Confidence: {round(confidence,2)}%
            </div>
            """, unsafe_allow_html=True)

            st.progress(int(confidence))

    else:
        st.warning("Please enter a message.")

st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------
# Footer
# ------------------------------------------
st.markdown('<div class="footer">Built with ❤️ | AI Powered | Streamlit App</div>', unsafe_allow_html=True)
