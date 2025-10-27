import streamlit as st
import re
import joblib
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.naive_bayes import MultinomialNB

# Page Setup
st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")

# Styling
st.markdown(
    """
    <style>
    .main {
        background-color: #F7F9FC;
        padding: 20px;
        border-radius: 12px;
    }
    .title {
        font-size: 36px;
        font-weight: 700;
        color: #2E3A87;
    }
    .subtitle {
        font-size: 18px;
        font-weight: 400;
        color: #445073;
        margin-bottom: 20px;
    }
    .result-box {
        padding: 20px;
        background: white;
        border-radius: 12px;
        border-left: 8px solid #4CAF50;
    }
    .spam-box {
        border-left: 8px solid #E53935;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# NLTK setup
nltk.download('stopwords', quiet=True)
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text, do_stem=True):
    text = str(text).lower()
    text = re.sub('[^a-z]', ' ', text)
    words = text.split()
    if do_stem:
        words = [ps.stem(w) for w in words if w not in stop_words]
    else:
        words = [w for w in words if w not in stop_words]
    return " ".join(words)


MODEL_PATH = "spam_model.pkl"
VECT_PATH = "vectorizer.pkl"

model = None
vectorizer = None

if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECT_PATH)
else:
    import pandas as pd
    df = pd.read_csv("spam.csv", encoding="latin-1")[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df['cleaned'] = df['message'].apply(lambda t: preprocess(t))
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label'].values
    model = MultinomialNB()
    model.fit(X, y)
    st.info("Training a temporary model (save trained model next time)")


# UI Header
st.markdown("<div class='title'>📩 Email & SMS Spam Detector</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Smart AI-powered classification with confidence score</div>", unsafe_allow_html=True)

# Input Box
user_input = st.text_area("✍️ Type your message here:", height=130, placeholder="Example: Congratulations! You won a free coupon!")

# Prediction button
if st.button("🚀 Check Spam", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter a message!")
    else:
        processed = preprocess(user_input)
        vectorized = vectorizer.transform([processed])
        prediction = model.predict(vectorized)[0]

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vectorized)[0][1] * 100
        else:
            proba = None

        label = "🚨 Spam Detected!" if prediction == 1 else "✅ Safe Message"
        box_class = "spam-box" if prediction == 1 else ""

        st.markdown(
            f"""
            <div class="result-box {box_class}">
                <h3>{label}</h3>
                {"<b>Spam Probability:</b> {:.2f}%".format(proba) if proba else ""}
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander("🔍 View Preprocessed Text"):
            st.write(processed)

