"""Streamlit demo: style-based misinformation signals for a news article.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from misinfo.features import FEATURE_LABELS
from misinfo.style_model import analyse_text, load_features, train_style_model

st.set_page_config(page_title="Misinformation style analyser", page_icon="📰", layout="wide")

MAX_CHARS = 50_000

# Illustrative snippets written for this demo. They are not real articles.
SAMPLES = {
    "Wire-style report (illustrative)": (
        "The city council approved a revised transport budget on Tuesday after a three-hour "
        "session. The plan allocates additional funding to bus maintenance and extends two "
        "routes to the northern districts. Officials said the changes would take effect in "
        "March, subject to a final review by the finance committee. Opposition members "
        "questioned the cost estimates but did not block the vote."
    ),
    "Clickbait-style post (illustrative)": (
        "SHOCKING!!! The secret they DON'T want you to know has finally been EXPOSED! "
        "Insiders reveal the whole thing was a hoax from the start. Why is the mainstream "
        "media silent? Who is really behind this cover-up? Share before it gets censored!"
    ),
}


@st.cache_resource(show_spinner="Training the style model (about a second)...")
def get_model(kind: str):
    return train_style_model(load_features(), kind=kind)


st.sidebar.title("📰 Misinformation style analyser")
page = st.sidebar.radio("Page", ["Analyse an article", "Model evaluation", "About"])
kind = st.sidebar.selectbox(
    "Model",
    ["gradient_boosting", "logistic_regression"],
    format_func=lambda k: {"gradient_boosting": "Gradient boosting", "logistic_regression": "Logistic regression"}[k],
)
st.sidebar.caption(
    "Style signals are not fact-checking. A well-written false story can look 'real' "
    "and an excited true one can look 'fake'."
)

model = get_model(kind)


def analyse_page() -> None:
    st.header("Analyse an article")
    st.write(
        "Paste a news article. The app measures eight writing-style signals and estimates how "
        "closely the style matches fake or real articles in the WELFake dataset."
    )
    sample = st.selectbox("Or start from a sample", ["(none)", *SAMPLES])
    default = SAMPLES.get(sample, "")
    text = st.text_area("Article text", value=default, height=220, max_chars=MAX_CHARS, key=f"text-{sample}")

    if not st.button("Analyse", type="primary"):
        return
    if len(text.split()) < 5:
        st.warning("Please paste at least a few sentences.")
        return

    result = analyse_text(model, text)
    p_fake = result["p_fake"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Style verdict", result["label"])
    c2.metric("Fake-style probability", f"{p_fake:.0%}")
    c3.metric("Words analysed", len(text.split()))
    if len(text.split()) < 40:
        st.info("Short texts give unreliable style signals. Longer articles work better.")

    st.subheader("What drove the score")
    exp = result["explanation"].copy()
    exp["signal"] = exp["feature"].map(FEATURE_LABELS)
    exp["direction"] = exp["push_towards_fake"].map(lambda v: "towards Fake" if v > 0 else "towards Real")
    st.bar_chart(exp.set_index("signal")["push_towards_fake"], horizontal=True)
    st.dataframe(
        exp[["signal", "value", "typical_real", "typical_fake", "direction"]].rename(
            columns={"value": "this article", "typical_real": "typical real", "typical_fake": "typical fake"}
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Bars come from the logistic-regression companion model (standardised value × coefficient), "
        "which shows the direction each signal pushes."
    )


def evaluation_page() -> None:
    st.header("Model evaluation")
    info = model.dataset
    st.write(
        f"Trained on **{info.rows_after_dedup:,}** feature rows after removing "
        f"**{info.duplicates_removed:,}** exact duplicates (WELFake repeats many articles). "
        f"De-duplicating before the split stops the same article landing in both train and test. "
        f"Held-out test set: **{model.test_size:,}** articles."
    )
    m = model.metrics
    cols = st.columns(5)
    for col, (name, key) in zip(
        cols,
        [("Accuracy", "accuracy"), ("Precision (fake)", "precision_fake"), ("Recall (fake)", "recall_fake"),
         ("F1 (fake)", "f1_fake"), ("ROC AUC", "roc_auc")],
    ):
        col.metric(name, f"{m[key]:.3f}")

    st.subheader("Confusion matrix")
    cm = pd.DataFrame(model.confusion, index=["Actual real", "Actual fake"], columns=["Predicted real", "Predicted fake"])
    st.dataframe(cm, use_container_width=False)

    st.subheader("Average signal by class (training split)")
    means = model.class_means.copy()
    means.index = means.index.map(FEATURE_LABELS)
    st.dataframe(means.style.format("{:.4f}"), use_container_width=True)

    st.info(
        "For context, the fine-tuned RoBERTa baseline in the report reached 0.973 accuracy on a "
        "750-article test split. Style signals alone are weaker. They are useful for explaining "
        "*why* text reads as sensational, which the gated hybrid model combines with RoBERTa."
    )


def about_page() -> None:
    st.header("About")
    st.markdown(
        """
This demo is part of **A Hybrid RoBERTa-Linguistic Framework for Robust Misinformation Detection**
(AIE241 NLP final project, Alamein International University).

The full research pipeline (`step1` to `step5`) fine-tunes RoBERTa and fuses it with eight linguistic
features through a learned sigmoid gate. The trained transformer weights are not stored in the
repository, so this public demo runs the **style-only** part of the system, trained live from
`linguistic_features.csv`.

**Limits.** WELFake is mostly 2016-era US political news. Style is not truth: this tool flags
writing that *looks like* fake news in that dataset, and it should never be the only basis for
judging an article.
"""
    )


{"Analyse an article": analyse_page, "Model evaluation": evaluation_page, "About": about_page}[page]()
