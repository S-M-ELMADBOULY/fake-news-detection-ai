import os
import re
import joblib
import streamlit as st


# ----------------- Rerun compatibility -----------------
def rerun():
    # Newer Streamlit: st.rerun()
    if hasattr(st, "rerun"):
        st.rerun()
    # Older Streamlit: st.experimental_rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()


# ----------------- Helpers -----------------
def clean_text(text: str, stop_words: set) -> str:
    text = str(text).lower()
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


def build_content(title: str, body: str) -> str:
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        return f"{title}. {body}"
    return title or body


def get_probs(model, X_vec):
    """
    Returns (real_prob, fake_prob) as floats in [0,1]
    label mapping in your training:
      0 = Fake
      1 = Real
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_vec)[0]
        # classes_ might not be [0,1] ordered; map carefully
        class_to_prob = {int(c): float(p) for c, p in zip(model.classes_, proba)}
        fake_prob = class_to_prob.get(0, 0.0)
        real_prob = class_to_prob.get(1, 0.0)
        return real_prob, fake_prob

    # Fallback if predict_proba not available
    pred = int(model.predict(X_vec)[0])
    if pred == 1:
        return 1.0, 0.0
    return 0.0, 1.0


# ----------------- i18n -----------------
TEXT = {
    "English": {
        "page_title": "Fake News Detector",
        "header": "Fake News Detector",
        "desc": "Enter a Title and Text (or either one) and the model will predict whether it is Real or Fake.",
        "settings": "Settings",
        "language": "Language",
        "examples": "Examples",
        "choose_example": "Choose an example",
        "load_example": "Load Example",
        "clear_inputs": "Clear Inputs",
        "title": "Title",
        "title_ph": "Enter the news title...",
        "text": "Text",
        "text_ph": "Paste the news text here...",
        "predict": "Predict",
        "save_example": "Save as Example",
        "saved_examples": "Your Saved Examples (this session)",
        "saved_ok": "Saved successfully.",
        "need_text": "Please enter a Title or Text first.",
        "need_before_save": "Write a title or text first, then save.",
        "model_missing": "Model files not found. Please train the model first and save it in models_saved/.",
        "result": "Result",
        "real": "Real",
        "fake": "Fake",
        "load_saved": "Load Saved Example",
        "title_label": "Title:",
        "text_label": "Text:",
    },
    "العربية": {
        "page_title": "كاشف الأخبار الكاذبة",
        "header": "كاشف الأخبار الكاذبة",
        "desc": "أدخل العنوان والنص (أو أحدهما) وسيقوم النموذج بالتنبؤ هل الخبر حقيقي أم كاذب.",
        "settings": "الإعدادات",
        "language": "اللغة",
        "examples": "أمثلة",
        "choose_example": "اختر مثال",
        "load_example": "تحميل المثال",
        "clear_inputs": "مسح الحقول",
        "title": "العنوان",
        "title_ph": "اكتب عنوان الخبر...",
        "text": "النص",
        "text_ph": "الصق نص الخبر هنا...",
        "predict": "تنبؤ",
        "save_example": "حفظ كمثال",
        "saved_examples": "أمثلتك المحفوظة (هذه الجلسة)",
        "saved_ok": "تم الحفظ بنجاح.",
        "need_text": "من فضلك اكتب عنوانًا أو نصًا أولًا.",
        "need_before_save": "اكتب عنوانًا أو نصًا ثم اضغط حفظ.",
        "model_missing": "ملفات النموذج غير موجودة. درّب النموذج أولًا واحفظه داخل models_saved/.",
        "result": "النتيجة",
        "real": "حقيقي",
        "fake": "كاذب",
        "load_saved": "تحميل المثال المحفوظ",
        "title_label": "العنوان:",
        "text_label": "النص:",
    },
}

# ----------------- Page config -----------------
st.set_page_config(page_title="Fake News Detector", layout="centered")

# Sidebar
st.sidebar.title(TEXT["English"]["settings"])
lang = st.sidebar.radio(
    TEXT["English"]["language"], options=["English", "العربية"], index=0
)
t = TEXT[lang]

# RTL styling for Arabic
if lang == "العربية":
    st.markdown(
        """
        <style>
        body, .stApp { direction: rtl; text-align: right; }
        .stTextInput label, .stTextArea label { direction: rtl; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title(t["settings"])
    st.sidebar.radio(
        t["language"], options=["English", "العربية"], index=1, key="lang_radio_dummy"
    )

# Main header
st.title(t["header"])
st.write(t["desc"])

# CSS for result circles (no emojis)
st.markdown(
    """
    <style>
    .score-wrap {
        display: flex;
        gap: 24px;
        justify-content: center;
        align-items: center;
        margin-top: 10px;
        margin-bottom: 6px;
        flex-wrap: wrap;
    }
    .score-card {
        width: 170px;
        height: 170px;
        border-radius: 999px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        color: white;
        font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
    }
    .score-title {
        font-size: 16px;
        opacity: 0.95;
        margin-bottom: 6px;
    }
    .score-value {
        font-size: 40px;
        font-weight: 800;
        line-height: 1;
    }
    .score-sub {
        margin-top: 6px;
        font-size: 12px;
        opacity: 0.9;
    }
    .green { background: #1f8a3b; }
    .red { background: #b3261e; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load artifacts
MODEL_PATH = "models_saved/fake_news_model.pkl"
VEC_PATH = "models_saved/tfidf_vectorizer.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
    st.error(t["model_missing"])
    st.stop()

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

# Lightweight stopwords (avoid NLTK download in web app)
BASIC_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "while",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "as",
    "by",
    "at",
    "from",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "you",
    "your",
    "we",
    "our",
    "they",
    "their",
    "he",
    "his",
    "she",
    "her",
    "them",
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "not",
    "no",
    "do",
    "does",
    "did",
    "doing",
    "can",
    "could",
    "should",
    "would",
    "will",
    "just",
}

# Examples
EXAMPLES = {
    "English": {
        "Example (Likely Fake)": {
            "title": "Miracle cure discovered overnight",
            "text": "Breaking: Scientists announce a miracle cure that works instantly for everyone with no side effects.",
        },
        "Example (Likely Real)": {
            "title": "Central bank announces policy update",
            "text": "The central bank released a statement outlining changes to interest rate policy and inflation expectations.",
        },
    },
    "العربية": {
        "مثال (غالبًا كاذب)": {
            "title": "اكتشاف علاج سحري خلال ليلة واحدة",
            "text": "عاجل: علماء يعلنون عن علاج سحري يشفي الجميع فورًا بدون أي آثار جانبية.",
        },
        "مثال (غالبًا حقيقي)": {
            "title": "البنك المركزي يعلن تحديثًا في السياسات",
            "text": "أصدر البنك المركزي بيانًا يوضح تغييرات في سياسة أسعار الفائدة وتوقعات التضخم.",
        },
    },
}

# Session state for inputs
if "title_input" not in st.session_state:
    st.session_state.title_input = ""
if "text_input" not in st.session_state:
    st.session_state.text_input = ""
if "custom_examples" not in st.session_state:
    st.session_state.custom_examples = []

# Examples section
with st.expander(t["examples"], expanded=True):
    example_keys = list(EXAMPLES[lang].keys())
    example_choice = st.selectbox(t["choose_example"], example_keys)

    c1, c2 = st.columns(2)
    with c1:
        if st.button(t["load_example"], use_container_width=True):
            st.session_state.title_input = EXAMPLES[lang][example_choice]["title"]
            st.session_state.text_input = EXAMPLES[lang][example_choice]["text"]
            rerun()
    with c2:
        if st.button(t["clear_inputs"], use_container_width=True):
            st.session_state.title_input = ""
            st.session_state.text_input = ""
            rerun()

# Inputs
title = st.text_input(
    t["title"], value=st.session_state.title_input, placeholder=t["title_ph"]
)
text = st.text_area(
    t["text"], value=st.session_state.text_input, height=230, placeholder=t["text_ph"]
)

# Actions
colA, colB = st.columns(2)
with colA:
    predict_btn = st.button(t["predict"], use_container_width=True)
with colB:
    save_example_btn = st.button(t["save_example"], use_container_width=True)

# Save custom example (session only)
if save_example_btn:
    combined = build_content(title, text)
    if not combined.strip():
        st.warning(t["need_before_save"])
    else:
        st.session_state.custom_examples.append(
            {"title": title, "text": text, "lang": lang}
        )
        st.success(t["saved_ok"])

# Show saved examples
if st.session_state.custom_examples:
    with st.expander(t["saved_examples"], expanded=False):
        for i, ex in enumerate(st.session_state.custom_examples, start=1):
            st.markdown(f"**Example {i}**")
            st.write(t["title_label"], ex["title"])
            st.write(t["text_label"], ex["text"])
            if st.button(f"{t['load_saved']} {i}", key=f"load_saved_{i}"):
                st.session_state.title_input = ex["title"]
                st.session_state.text_input = ex["text"]
                rerun()

# Prediction output
if predict_btn:
    combined = build_content(title, text)
    if not combined.strip():
        st.warning(t["need_text"])
    else:
        cleaned = clean_text(combined, BASIC_STOPWORDS)
        vec = vectorizer.transform([cleaned])

        real_prob, fake_prob = get_probs(model, vec)

        real_pct = round(real_prob * 100, 2)
        fake_pct = round(fake_prob * 100, 2)

        st.subheader(t["result"])

        st.markdown(
            f"""
            <div class="score-wrap">
                <div class="score-card green">
                    <div class="score-title">{t["real"]}</div>
                    <div class="score-value">{real_pct:.2f}%</div>
                    <div class="score-sub">probability</div>
                </div>
                <div class="score-card red">
                    <div class="score-title">{t["fake"]}</div>
                    <div class="score-value">{fake_pct:.2f}%</div>
                    <div class="score-sub">probability</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
