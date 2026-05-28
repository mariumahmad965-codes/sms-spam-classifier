import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download('punkt',     quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Load saved model & vectorizer ──────────────────────────────────────────
model  = pickle.load(open('spam_classifier_model.pkl', 'rb'))
tfidf  = pickle.load(open('tfidf_vectorizer.pkl',      'rb'))

ps         = PorterStemmer()
stop_words = set(stopwords.words('english'))

# ── Text preprocessing (same as notebook) ──────────────────────────────────
def transform_text(text):
    text   = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)

# ── Page configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title = "SMS Spam Classifier",
    page_icon  = "📱",
    layout     = "centered"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f2f6; }
    .title-box {
        background: linear-gradient(135deg, #667eea, #764ba2);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
        color: white;
    }
    .result-spam {
        background-color: #ffe0e0;
        border-left: 6px solid #e53935;
        padding: 20px;
        border-radius: 10px;
        font-size: 22px;
        font-weight: bold;
        color: #b71c1c;
    }
    .result-ham {
        background-color: #e0f7e9;
        border-left: 6px solid #43a047;
        padding: 20px;
        border-radius: 10px;
        font-size: 22px;
        font-weight: bold;
        color: #1b5e20;
    }
    .info-box {
        background-color: #e8eaf6;
        padding: 15px;
        border-radius: 10px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
    <h1>📱 SMS Spam Classifier</h1>
    <p style="font-size:16px; margin:0;">
        AI-powered tool to detect spam messages instantly
    </p>
    <p style="font-size:13px; margin-top:8px; opacity:0.85;">
        Mid-Term Project &nbsp;|&nbsp; Marium Ahmad &nbsp;|&nbsp; AI Course
    </p>
</div>
""", unsafe_allow_html=True)

# ── Input area ──────────────────────────────────────────────────────────────
st.subheader("✍️ Enter your SMS message below:")
input_sms = st.text_area(
    label       = "",
    placeholder = "e.g. Congratulations! You won a FREE prize! Call NOW...",
    height      = 150,
    key         = "sms_input"
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("🔍 Check Message", use_container_width=True)

st.markdown("---")

# ── Prediction ──────────────────────────────────────────────────────────────
if predict_btn:
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message first!")
    else:
        # Preprocess
        processed = transform_text(input_sms)
        # Vectorize
        vector    = tfidf.transform([processed]).toarray()
        # Predict
        result    = model.predict(vector)[0]

        st.subheader("🎯 Prediction Result:")

        if result == 1:
            st.markdown("""
            <div class="result-spam">
                🚨 &nbsp; SPAM MESSAGE DETECTED!
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="info-box">
                ⚠️ <b>This message looks like SPAM.</b><br>
                Be careful! Do not click any links or share personal information.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-ham">
                ✅ &nbsp; This is a HAM (Safe) Message!
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="info-box">
                👍 <b>This message appears to be safe.</b><br>
                No spam patterns were detected.
            </div>
            """, unsafe_allow_html=True)

        # Show preprocessing steps
        with st.expander("🔬 See how the message was processed"):
            st.write("**Original message:**")
            st.info(input_sms)
            st.write("**After preprocessing (stopwords removed, stemmed):**")
            st.success(processed)

# ── Try example buttons ─────────────────────────────────────────────────────
st.markdown("---")
st.subheader("💡 Try these example messages:")

ex_col1, ex_col2 = st.columns(2)

with ex_col1:
    if st.button("🚨 Spam Example 1"):
        st.session_state['sms_input'] = "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461."
        st.rerun()
    if st.button("🚨 Spam Example 2"):
        st.session_state['sms_input'] = "Congratulations! You've WON a FREE iPhone. Click here NOW to claim your prize!!!"
        st.rerun()

with ex_col2:
    if st.button("✅ Ham Example 1"):
        st.session_state['sms_input'] = "Hey, are you coming to college tomorrow? Let me know!"
        st.rerun()
    if st.button("✅ Ham Example 2"):
        st.session_state['sms_input'] = "Ok lar... Joking wif u oni... Don be so serious la."
        st.rerun()

# ── About section ───────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("ℹ️ About this Project"):
    st.markdown("""
    ### 📌 SMS Spam Classifier
    
    This project was built as a **Mid-Term AI Project** and covers:
    
    | Step | Description |
    |------|-------------|
    | 1. Data Cleaning     | Removed duplicates, renamed columns |
    | 2. EDA               | Visualized spam vs ham patterns |
    | 3. Text Preprocessing| Tokenization, stopword removal, stemming |
    | 4. Model Building    | Trained 7 ML models |
    | 5. Evaluation        | Accuracy, Precision, Recall, F1-Score |
    | 6. Improvement       | Voting Classifier + TF-IDF Bigrams |
    | 7. Website           | Built with Streamlit |
    | 8. Deployment        | Hosted on Streamlit Cloud |
    
    **Dataset:** UCI SMS Spam Collection (5572 messages)  
    **Algorithm:** Voting Classifier (Naive Bayes + Logistic Regression)  
    **Student:** Marium Ahmad
    """)
