"""
Inbox Desk — Spam Screening — Streamlit Web App
------------------------------------------------
BEFORE YOU RUN THIS:
  1. Install dependencies:
       pip install streamlit pandas scikit-learn
  2. Make sure "completeSpamAssassin.csv" is in this same folder.
  3. Run with:
       streamlit run app.py
     (NOT "python app.py" — Streamlit apps must be launched with the
     "streamlit run" command.)
"""

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Page config + styling — Dark Navy & Indigo/Purple theme (matched to photo)
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Inbox Desk — Spam Screening", page_icon="📬", layout="wide")

st.markdown("""
<style>
    /* Dark Navy & Indigo Theme inspired by AI Resume Analyzer interface */
    .stApp {
        background-color: #080B13;
        color: #E2E8F0;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #0E1422 !important;
        border-right: 1px solid #1B2438 !important;
    }

    /* Sidebar headers and text */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #F8FAFC !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span {
        color: #94A3B8 !important;
    }

    .sidebar-category {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        color: #818CF8 !important;
        text-transform: uppercase;
        margin-top: 12px;
        margin-bottom: 8px;
    }

    .eyebrow-badge {
        display: inline-block;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        color: #818CF8;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .main-title {
        font-size: 2.25rem;
        font-weight: 800;
        color: #818CF8;
        letter-spacing: -0.5px;
        margin-bottom: 8px;
        margin-top: 0px;
    }

    .sub-title {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 20px;
    }

    /* Text Area */
    textarea {
        background-color: #111726 !important;
        color: #E2E8F0 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
    }
    textarea:focus {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
    }

    /* Metrics Cards */
    div[data-testid="stMetric"] {
        background-color: #111726 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        padding: 16px !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #94A3B8 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #818CF8 !important;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.39) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
        box-shadow: 0 6px 20px 0 rgba(99, 102, 241, 0.5) !important;
        transform: translateY(-1px) !important;
    }

    /* Radio buttons & Checkboxes */
    div[role="radiogroup"] label {
        color: #94A3B8 !important;
    }
    div[role="radiogroup"] label:hover {
        color: #E2E8F0 !important;
    }

    /* Horizontal Dividers */
    hr {
        border-color: #1E293B !important;
    }

    /* Progress bar */
    div.stProgress > div > div > div > div {
        background-color: #6366F1 !important;
    }

    /* Code tags */
    code {
        background-color: #111726 !important;
        color: #A5B4FC !important;
        border: 1px solid #1E293B !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Train the model (cached so it only trains once per session)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    df = pd.read_csv("completeSpamAssassin.csv")
    df = df.drop("Unnamed: 0", axis=1)
    df = df.dropna(subset=["Body"])
    df["Body"] = df["Body"].astype(str)

    X = df["Body"]
    y = df["Label"]

    vectorizer = CountVectorizer(stop_words="english")
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.20, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    return model, vectorizer, acc, report, len(df), int((y == 1).sum()), int((y == 0).sum())


model, vectorizer, acc, report, n_rows, n_spam, n_ham = load_model()


# ---------------------------------------------------------------------------
# Sidebar — Model Control
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="sidebar-category">SPAM SCREENING</div>', unsafe_allow_html=True)
    st.markdown("## 📬 Model Control")
    st.markdown("Upload or paste email text to get instant feedback on spam likelihood.")
    
    st.markdown("---")
    st.markdown('<div class="sidebar-category">MODEL DETAILS</div>', unsafe_allow_html=True)
    st.markdown("🔹 **Algorithm:** Logistic Regression")
    st.markdown("🔹 **Features:** CountVectorizer (bag of words)")
    st.markdown(f"🔹 **Dataset:** SpamAssassin corpus ({n_rows:,} emails)")
    st.markdown(f"🔹 **Test Accuracy:** {acc*100:.1f}%")

    st.markdown("---")
    st.markdown('<div class="sidebar-category">SETTINGS</div>', unsafe_allow_html=True)
    show_words = st.checkbox("Show top influencing words", value=True)

    st.markdown("---")
    st.markdown('<div class="sidebar-category">CORPUS BREAKDOWN</div>', unsafe_allow_html=True)
    st.markdown(f"🟠 Spam: **{n_spam:,}**")
    st.markdown(f"🟢 Not Spam: **{n_ham:,}**")


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.markdown('<div class="eyebrow-badge">POWERED BY SCIKIT-LEARN & LOGISTIC REGRESSION</div>', unsafe_allow_html=True)
st.markdown('<h1 class="main-title">Inbox Desk — Spam Screening</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Get a detailed breakdown of email text, spam likelihood score, and actionable suggestions — in seconds.</p>', unsafe_allow_html=True)

st.markdown("---")

col1, col2 = st.columns([1.3, 1])

with col1:
    st.markdown('<div class="sidebar-category">MESSAGE UNDER REVIEW</div>', unsafe_allow_html=True)

    sample_choice = st.radio(
        "Quick load a sample:",
        ["None", "Spam sample", "Clean sample"],
        horizontal=True,
    )

    SAMPLE_SPAM = """URGENT: You have WON a $1,000,000 CASH PRIZE!!!

Dear Winner,

Congratulations! Your email address has been selected in our international lottery draw. To claim your prize of $1,000,000 USD, please send us your full name, bank account details, and a processing fee of $200 via wire transfer within 24 hours.

Click here now: http://claim-your-prize-now.biz/winner

Act fast, this offer expires soon!!!

Regards,
Prize Committee"""

    SAMPLE_HAM = """Hi Priya,

Attaching the revised budget spreadsheet for Q3. Could you review the marketing line items before our sync on Thursday?

Let me know if the numbers on slide 4 look off — I want to double check with finance before we present.

Thanks,
Daniel"""

    default_text = ""
    if sample_choice == "Spam sample":
        default_text = SAMPLE_SPAM
    elif sample_choice == "Clean sample":
        default_text = SAMPLE_HAM

    email_text = st.text_area("Email body", value=default_text, height=320, label_visibility="collapsed")

with col2:
    st.markdown('<div class="sidebar-category">VERDICT</div>', unsafe_allow_html=True)

    if st.button("📨 Run Screening", type="primary"):
        if not email_text.strip():
            st.warning("Paste a message first — there's nothing to screen.")
        else:
            vec = vectorizer.transform([email_text])
            pred = model.predict(vec)[0]
            proba = model.predict_proba(vec)[0]
            spam_prob = proba[1] * 100
            ham_prob = proba[0] * 100

            if pred == 1:
                st.error("🚩 SPAM")
            else:
                st.success("✅ CLEAR — Not Spam")

            m1, m2 = st.columns(2)
            m1.metric("Spam likelihood", f"{spam_prob:.1f}%")
            m2.metric("Not-spam likelihood", f"{ham_prob:.1f}%")

            st.progress(int(spam_prob))

            if show_words:
                st.markdown("---")
                st.markdown("**Words that swayed the call**")

                feature_names = vectorizer.get_feature_names_out()
                coefs = model.coef_[0]
                nz_indices = vec.nonzero()[1]

                contributions = sorted(
                    [(feature_names[i], coefs[i]) for i in nz_indices],
                    key=lambda x: abs(x[1]), reverse=True
                )[:8]

                if contributions:
                    for word, weight in contributions:
                        direction = "🔴 toward spam" if weight > 0 else "🟢 toward clean"
                        st.markdown(f"- `{word}` — {direction} ({weight:+.2f})")
                else:
                    st.caption("No recognized vocabulary in this message.")
    else:
        st.caption("Paste a message and click Run Screening to see a call.")

st.markdown("---")
st.caption(f"Test accuracy: {acc*100:.1f}% · Spam recall: {report['1']['recall']*100:.1f}% · Not-spam recall: {report['0']['recall']*100:.1f}%")

