"""
Moctale Review Sentiment Analyzer: chatbot interface

A single chat screen: type a review of the Moctale app, press send, and the
three trained models (Bag of Words, TF-IDF, Bernoulli Naive Bayes) each give
their sentiment, followed by the majority verdict.

Run:  streamlit run app.py
"""

import streamlit as st

from app_modules.predict import LOW_CONFIDENCE, load_model_info, load_models, predict_review
from app_modules.text_processing import is_mostly_latin

st.set_page_config(page_title="Moctale Review Analyzer", page_icon="🎬", layout="centered")

COLORS = {"Positive": "#2F9E44", "Neutral": "#868E96", "Negative": "#E03131"}

st.markdown(
    """
    <style>
      #MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
      .block-container {padding-top: 2rem; max-width: 760px;}
      .verdict {font-size: 1.15rem; font-weight: 600; margin-bottom: .4rem;}
      table.results {border-collapse: collapse; width: 100%; margin: .3rem 0 .4rem;}
      table.results th, table.results td {padding: .35rem .6rem; text-align: left;
                                          border-bottom: 1px solid rgba(128,128,128,.25);}
      table.results th {font-weight: 600; font-size: .85rem; opacity: .75;}
      .note {font-size: .85rem; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models ...")
def get_models():
    return load_models("models"), load_model_info("models")


def colored(label):
    return f'<span style="color:{COLORS[label]}; font-weight:600">{label}</span>'


def format_reply(review):
    if not is_mostly_latin(review):
        return ('<div class="note">The models were trained on English and Hinglish '
                "(Hindi written in English letters) reviews. Please type the review in "
                "English letters.</div>")

    out = predict_review(review, models)
    if not out["processed_text"]:
        return ('<div class="note">There are no meaningful words left after cleaning. '
                "Try a longer review.</div>")

    rows = "".join(
        f"<tr><td>{r['model']}</td><td>{colored(r['label'])}</td>"
        f"<td>{r['confidence'] * 100:.1f}%</td></tr>"
        for r in out["results"]
    )
    agree = {3: "all three models agree", 2: "two of three models agree",
             1: "the models disagree; the most confident one is used"}[out["votes"]]
    html = (
        f'<div class="verdict">Sentiment: {colored(out["final_label"])}</div>'
        f'<div class="note">Majority vote: {agree}.</div>'
        f'<table class="results"><tr><th>Model</th><th>Prediction</th><th>Confidence</th></tr>'
        f"{rows}</table>"
    )
    if max(r["confidence"] for r in out["results"]) < LOW_CONFIDENCE:
        html += ('<div class="note">⚠ Low confidence: the review may be mixed, very short '
                 "or use words the models rarely saw.</div>")
    return html


GREETING = (
    "Hi! I analyse reviews of the <b>Moctale</b> app. Type a review and I'll tell you "
    "whether it is <b>Positive</b>, <b>Neutral</b> or <b>Negative</b>, using three models: "
    "Bag of Words, TF-IDF and Bernoulli Naive Bayes, trained on Play Store reviews of "
    "Moctale and similar movie apps."
)

st.markdown("### 🎬 Moctale Review Analyzer")

try:
    models, model_info = get_models()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            st.markdown(msg["content"], unsafe_allow_html=True)
        else:
            st.text(msg["content"])

review = st.chat_input("Type a review of the Moctale app ...")
if review and review.strip():
    st.session_state.messages.append({"role": "user", "content": review})
    with st.chat_message("user"):
        st.text(review)
    reply = format_reply(review)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply, unsafe_allow_html=True)
