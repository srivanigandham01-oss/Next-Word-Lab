"""NextWord Lab — Interactive Multi-Sentence Next-Word Prediction Studio.

Built with Python & Streamlit featuring:
- Classical Trigram N-gram model with Bigram backoff & regex tokenization
- Editable multi-sentence training corpus with live retraining
- Clickable starter prompts & Top-5 prediction chips (session state callbacks)
- Iterative "Auto-Complete Next 5 Words" generator with step trace
- Optional Hugging Face `distilgpt2` (PyTorch) comparison tab with caching
- Custom dark-theme UI (deep slate/charcoal, electric indigo & teal accents)
"""

from __future__ import annotations

import html
from typing import List

import pandas as pd
import streamlit as st

from nlp_engine import (
    DEFAULT_CORPUS,
    STARTER_PROMPTS,
    AutoCompleteStep,
    NGramModel,
    Prediction,
    PredictionResult,
    append_word_smart,
    check_transformer_available,
    load_distilgpt2,
    predict_with_transformer,
    tokenize_sentences,
    tokenize_words,
)

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NextWord Lab · NLP Prediction Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom Dark Theme CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --bg-base: #0B0F19;
    --bg-surface: #111827;
    --bg-elevated: #172033;
    --border-subtle: #243049;
    --border-strong: #33415E;
    --text-primary: #F8FAFC;
    --text-secondary: #CBD5E1;
    --text-muted: #94A3B8;
    --accent-indigo: #6366F1;
    --accent-indigo-hover: #818CF8;
    --accent-teal: #14B8A6;
    --accent-teal-hover: #2DD4BF;
    --accent-amber: #F59E0B;
    --accent-rose: #F43F5E;
}

/* Global canvas & background glow */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-base);
    background-image:
        radial-gradient(ellipse 65% 45% at 15% -5%, rgba(99, 102, 241, 0.22), transparent 60%),
        radial-gradient(ellipse 55% 40% at 88% 0%, rgba(20, 184, 166, 0.16), transparent 55%),
        radial-gradient(ellipse 50% 45% at 50% 100%, rgba(99, 102, 241, 0.10), transparent 60%);
    background-attachment: fixed;
}

/* Keep header transparent & clean */
header[data-testid="stHeader"] {
    background: rgba(11, 15, 25, 0.55);
    backdrop-filter: blur(10px);
}

.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1280px !important;
}

/* Hide Streamlit footer & menu clutter */
#MainMenu, footer {
    visibility: hidden;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(23, 32, 51, 0.92) 0%, rgba(17, 24, 39, 0.96) 100%);
    border: 1px solid var(--border-strong);
    border-radius: 20px;
    padding: 1.65rem 2rem;
    margin-bottom: 1.15rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 18px 45px rgba(0, 0, 0, 0.38);
}

.hero-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent-indigo) 0%, var(--accent-teal) 55%, #38BDF8 100%);
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent-teal-hover);
    background: rgba(20, 184, 166, 0.12);
    border: 1px solid rgba(20, 184, 166, 0.32);
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    margin-bottom: 0.7rem;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.35rem;
    font-weight: 700;
    line-height: 1.12;
    margin: 0 0 0.45rem 0;
    background: linear-gradient(95deg, #FFFFFF 0%, #C7D2FE 55%, #99F6E4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    color: var(--text-secondary);
    font-size: 0.98rem;
    line-height: 1.5;
    margin: 0;
    max-width: 780px;
}

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.25rem;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.kpi-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.82rem 1rem;
    backdrop-filter: blur(8px);
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.kpi-card:hover {
    border-color: rgba(99, 102, 241, 0.55);
    transform: translateY(-1px);
}

.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.2rem;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}

/* Section Card Headers */
.section-card {
    background: rgba(17, 24, 39, 0.88);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
}

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 0.25rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

.section-caption {
    font-size: 0.84rem;
    color: var(--text-muted);
    margin: 0 0 0.55rem 0;
    line-height: 1.45;
}

/* Streamlit bordered containers styled as cohesive cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 24, 39, 0.84);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.45rem !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.24);
}

/* Tabs */
div[data-baseweb="tab-list"] {
    background: rgba(17, 24, 39, 0.82);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.35rem;
    gap: 0.35rem;
    margin-bottom: 1rem;
}

button[data-baseweb="tab"] {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    color: var(--text-muted) !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.05rem !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.18s ease !important;
}

button[data-baseweb="tab"]:hover {
    color: var(--text-primary) !important;
    background: rgba(99, 102, 241, 0.12) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #FFFFFF !important;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.88), rgba(79, 70, 229, 0.95)) !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.32) !important;
}

div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Text Areas */
div[data-testid="stTextArea"] label p {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
}

div[data-testid="stTextArea"] textarea {
    background-color: #0D1322 !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.58 !important;
    padding: 0.85rem 0.95rem !important;
    caret-color: var(--accent-teal-hover) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent-indigo) !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22) !important;
}

/* Buttons — Secondary chips */
div.stButton > button,
button[data-testid="stBaseButton-secondary"] {
    background: linear-gradient(180deg, #1B253B 0%, #151D30 100%) !important;
    color: #E2E8F0 !important;
    border: 1px solid #304060 !important;
    border-radius: 11px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.48rem 0.78rem !important;
    transition: all 0.16s ease !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.22) !important;
}

div.stButton > button:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background: linear-gradient(135deg, rgba(20, 184, 166, 0.22), rgba(99, 102, 241, 0.28)) !important;
    border-color: var(--accent-teal-hover) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(20, 184, 166, 0.18) !important;
}

div.stButton > button:active,
button[data-testid="stBaseButton-secondary"]:active {
    transform: translateY(0) !important;
}

/* Buttons — Primary action */
button[data-testid="stBaseButton-primary"],
button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #14B8A6 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35) !important;
}

button[data-testid="stBaseButton-primary"]:hover,
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #818CF8 0%, #2DD4BF 100%) !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(20, 184, 166, 0.32) !important;
}

/* Status / Method Banner */
.method-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.7rem;
    background: #0E1526;
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.85rem 1.05rem;
    margin: 0.65rem 0 0.85rem 0;
}

.method-banner-left {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
}

.method-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

.badge-trigram {
    color: #5EEAD4;
    background: rgba(20, 184, 166, 0.14);
    border: 1px solid rgba(20, 184, 166, 0.45);
}

.badge-bigram {
    color: #FCD34D;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
}

.badge-unseen {
    color: #FDA4AF;
    background: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.45);
}

.badge-transformer {
    color: #C7D2FE;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(99, 102, 241, 0.50);
}

.context-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #E2E8F0;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.32);
    border-radius: 8px;
    padding: 0.22rem 0.58rem;
}

.method-note {
    width: 100%;
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
}

/* Prediction Breakdown Rows */
.pred-row {
    background: linear-gradient(180deg, rgba(23, 32, 51, 0.72), rgba(15, 23, 42, 0.86));
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.68rem 0.9rem;
    margin-bottom: 0.52rem;
    transition: border-color 0.18s ease;
}

.pred-row:hover {
    border-color: rgba(99, 102, 241, 0.55);
}

.pred-row-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 0.38rem;
}

.pred-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.pred-rank {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: #94A3B8;
    background: #0B1120;
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.1rem 0.42rem;
}

.pred-word {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #FFFFFF;
}

.pred-source-mini {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    padding: 0.1rem 0.45rem;
    border-radius: 999px;
    border: 1px solid var(--border-subtle);
    color: var(--text-muted);
}

.pred-stats {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.80rem;
}

.pred-prob {
    color: #5EEAD4;
    font-weight: 600;
}

.pred-prob-tf {
    color: #A5B4FC;
    font-weight: 600;
}

.pred-count {
    color: var(--text-muted);
}

.bar-track {
    width: 100%;
    height: 7px;
    background: #0B1120;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(51, 65, 94, 0.45);
}

.bar-fill-trigram {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366F1 0%, #14B8A6 100%);
}

.bar-fill-bigram {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #D97706 0%, #FBBF24 100%);
}

.bar-fill-transformer {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366F1 0%, #38BDF8 100%);
}

/* Auto-complete trace strip */
.trace-card {
    background: rgba(20, 184, 166, 0.08);
    border: 1px solid rgba(20, 184, 166, 0.30);
    border-radius: 12px;
    padding: 0.72rem 0.9rem;
    margin-top: 0.75rem;
}

.trace-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #5EEAD4;
    margin-bottom: 0.45rem;
}

.trace-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.trace-chip {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(99, 102, 241, 0.38);
    border-radius: 8px;
    padding: 0.28rem 0.58rem;
    font-size: 0.79rem;
    color: #F1F5F9;
    font-family: 'JetBrains Mono', monospace;
}

.trace-chip span {
    color: #94A3B8;
    font-size: 0.72rem;
}

/* Explainer list */
.flow-step {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    padding: 0.55rem 0.65rem;
    background: #0E1526;
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    margin-bottom: 0.48rem;
}

.flow-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: #FFFFFF;
    background: linear-gradient(135deg, #6366F1, #4F46E5);
    border-radius: 7px;
    padding: 0.16rem 0.46rem;
    flex-shrink: 0;
    margin-top: 0.05rem;
}

.flow-body {
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.42;
}

.flow-body code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #5EEAD4;
    background: rgba(20, 184, 166, 0.1);
    padding: 0.08rem 0.3rem;
    border-radius: 5px;
}

/* Empty state card */
.empty-state {
    background: rgba(244, 63, 94, 0.07);
    border: 1px dashed rgba(244, 63, 94, 0.38);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    color: #FECDD3;
    font-size: 0.88rem;
    line-height: 1.5;
}

.info-callout {
    background: rgba(99, 102, 241, 0.09);
    border: 1px solid rgba(99, 102, 241, 0.32);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    color: var(--text-secondary);
    font-size: 0.86rem;
    line-height: 1.5;
}

.info-callout code {
    font-family: 'JetBrains Mono', monospace;
    color: #5EEAD4;
    background: rgba(15, 23, 42, 0.8);
    padding: 0.12rem 0.36rem;
    border-radius: 5px;
}

/* Toggle & Dataframe styling polish */
div[data-testid="stToggle"] label p {
    color: var(--text-secondary) !important;
    font-size: 0.86rem !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
}

/* Subtle horizontal rule */
.soft-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(51, 65, 94, 0.85), transparent);
    margin: 0.75rem 0;
}

.mini-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 0.25rem 0 0.45rem 0;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Caching Helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_trained_model(corpus: str) -> NGramModel:
    """Train and cache the N-gram model keyed on corpus text."""
    return NGramModel().train(corpus)


@st.cache_resource(show_spinner="Loading Hugging Face `distilgpt2` (cached for future runs)...")
def get_transformer_bundle():
    """Load and cache the optional `distilgpt2` tokenizer, model, and device."""
    return load_distilgpt2()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "corpus_text" not in st.session_state:
    st.session_state["corpus_text"] = DEFAULT_CORPUS
if "input_text" not in st.session_state:
    st.session_state["input_text"] = STARTER_PROMPTS[0]["text"]
if "autocomplete_trace" not in st.session_state:
    st.session_state["autocomplete_trace"] = []
if "enable_transformer" not in st.session_state:
    st.session_state["enable_transformer"] = False


# ---------------------------------------------------------------------------
# Session State Callbacks (run BEFORE widgets render — zero double-click bugs)
# ---------------------------------------------------------------------------
def cb_set_prompt(prompt_text: str) -> None:
    st.session_state["input_text"] = prompt_text
    st.session_state["autocomplete_trace"] = []


def cb_append_word(word: str) -> None:
    st.session_state["input_text"] = append_word_smart(
        st.session_state.get("input_text", ""), word
    )
    st.session_state["autocomplete_trace"] = []


def cb_add_period() -> None:
    current = st.session_state.get("input_text", "").rstrip()
    if current and current[-1] not in ".!?":
        st.session_state["input_text"] = f"{current}."
    st.session_state["autocomplete_trace"] = []


def cb_clear_input() -> None:
    st.session_state["input_text"] = ""
    st.session_state["autocomplete_trace"] = []


def cb_autocomplete(n_words: int = 5) -> None:
    model = get_trained_model(st.session_state.get("corpus_text", DEFAULT_CORPUS))
    updated_text, steps = model.auto_complete(
        st.session_state.get("input_text", ""), n_words=n_words
    )
    st.session_state["input_text"] = updated_text
    st.session_state["autocomplete_trace"] = steps


def cb_reset_corpus() -> None:
    st.session_state["corpus_text"] = DEFAULT_CORPUS
    st.session_state["autocomplete_trace"] = []


# ---------------------------------------------------------------------------
# Reusable HTML Renderers (always flush-left so Markdown never makes code blocks)
# ---------------------------------------------------------------------------
def render_prediction_bars(
    predictions: List[Prediction], is_transformer: bool = False
) -> None:
    """Render sleek horizontal probability bars with count and source tags."""
    if not predictions:
        return

    chunks: List[str] = []
    for idx, pred in enumerate(predictions, start=1):
        safe_word = html.escape(pred.word)
        width_pct = max(2.5, min(100.0, pred.probability))

        if is_transformer:
            bar_class = "bar-fill-transformer"
            prob_class = "pred-prob-tf"
            count_html = "pretrained LM"
            src_label = "distilgpt2"
        elif pred.source == "Bigram fallback":
            bar_class = "bar-fill-bigram"
            prob_class = "pred-prob"
            count_html = f"count {pred.count}/{pred.total}"
            src_label = "Bigram"
        else:
            bar_class = "bar-fill-trigram"
            prob_class = "pred-prob"
            count_html = f"count {pred.count}/{pred.total}"
            src_label = "Trigram"

        chunks.append(
            f'<div class="pred-row">'
            f'<div class="pred-row-top">'
            f'<div class="pred-left">'
            f'<span class="pred-rank">#{idx}</span>'
            f'<span class="pred-word">{safe_word}</span>'
            f'<span class="pred-source-mini">{src_label}</span>'
            f'</div>'
            f'<div class="pred-stats">'
            f'<span class="{prob_class}">{pred.probability:.1f}%</span>'
            f'<span class="pred-count">· {count_html}</span>'
            f'</div>'
            f'</div>'
            f'<div class="bar-track">'
            f'<div class="{bar_class}" style="width:{width_pct:.1f}%;"></div>'
            f'</div>'
            f'</div>'
        )
    st.markdown("".join(chunks), unsafe_allow_html=True)


def render_method_banner(result: PredictionResult, word_count: int, sent_count: int) -> None:
    """Display active prediction method badge, context tuple, and stats."""
    if result.method == "Trigram match":
        badge_class = "badge-trigram"
        badge_icon = "●"
    elif result.method == "Bigram fallback":
        badge_class = "badge-bigram"
        badge_icon = "◐"
    else:
        badge_class = "badge-unseen"
        badge_icon = "○"

    safe_method = html.escape(result.method)
    safe_ctx = html.escape(result.context_label)
    safe_note = html.escape(result.note)

    banner_html = (
        f'<div class="method-banner">'
        f'<div class="method-banner-left">'
        f'<span class="method-badge {badge_class}">{badge_icon} {safe_method}</span>'
        f'<span class="context-pill">context: {safe_ctx}</span>'
        f'</div>'
        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.78rem;color:#94A3B8;">'
        f'{sent_count} sentence(s) · {word_count} word(s)'
        f'</div>'
        f'<div class="method-note">{safe_note}</div>'
        f'</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def render_autocomplete_trace(steps: List[AutoCompleteStep]) -> None:
    """Display the step-by-step trace after Auto-Complete Next 5 Words."""
    if not steps:
        return
    chip_items = []
    for s in steps:
        safe_word = html.escape(s.word)
        tag = "3g" if s.method == "Trigram match" else "2g"
        chip_items.append(
            f'<div class="trace-chip">+{s.step} {safe_word} '
            f'<span>({s.probability:.0f}% · {tag})</span></div>'
        )
    trace_html = (
        f'<div class="trace-card">'
        f'<div class="trace-title">Auto-Complete Trace ({len(steps)} word(s) appended)</div>'
        f'<div class="trace-chips">{"".join(chip_items)}</div>'
        f'</div>'
    )
    st.markdown(trace_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Train Model (instant & cached)
# ---------------------------------------------------------------------------
model = get_trained_model(st.session_state["corpus_text"])

# ---------------------------------------------------------------------------
# Hero Header & Live Corpus Metrics
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero-card">'
    '<div class="hero-eyebrow">⚡ Classical N-Gram · Trigram Backoff · Optional distilgpt2</div>'
    '<h1 class="hero-title">NextWord Lab</h1>'
    '<p class="hero-subtitle">'
    'Interactive multi-sentence next-word prediction studio. Edit the training corpus for instant retraining, '
    'click Top-5 prediction chips to build paragraphs seamlessly, and optionally compare classical N-gram '
    'probabilities against Hugging Face <code>distilgpt2</code>.'
    '</p>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="kpi-grid">'
    f'<div class="kpi-card"><div class="kpi-label">Vocabulary</div><div class="kpi-value">{model.vocab_size:,}</div></div>'
    f'<div class="kpi-card"><div class="kpi-label">Total Tokens</div><div class="kpi-value">{model.total_tokens:,}</div></div>'
    f'<div class="kpi-card"><div class="kpi-label">Sentences</div><div class="kpi-value">{model.sentence_count:,}</div></div>'
    f'<div class="kpi-card"><div class="kpi-label">Unique Bigrams</div><div class="kpi-value">{model.unique_bigrams:,}</div></div>'
    f'<div class="kpi-card"><div class="kpi-label">Unique Trigrams</div><div class="kpi-value">{model.unique_trigrams:,}</div></div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_compare, tab_inspector = st.tabs(
    [
        "⚡ N-gram Predictor",
        "🤖 Compare with Transformer",
        "📊 Corpus Inspector",
    ]
)

# ===========================================================================
# TAB 1: CLASSICAL N-GRAM PREDICTOR
# ===========================================================================
with tab_predict:
    col_main, col_corpus = st.columns([1.62, 1.0], gap="large")

    with col_main:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">✍️ Multi-Sentence Input</div>'
                '<div class="section-caption">'
                'Pick a starter prompt or type multiple sentences. Predictions inspect the last 1–2 words '
                'of your active sentence (or predict sentence starters after a period).'
                '</div>',
                unsafe_allow_html=True,
            )

            # Starter prompt buttons
            st.markdown('<div class="mini-label">Starter Prompts</div>', unsafe_allow_html=True)
            prompt_cols = st.columns(len(STARTER_PROMPTS))
            for col, item in zip(prompt_cols, STARTER_PROMPTS):
                with col:
                    st.button(
                        item["label"],
                        key=f"starter_{item['label']}",
                        on_click=cb_set_prompt,
                        args=(item["text"],),
                        width="stretch",
                    )

            # Main text area bound directly to session state key
            st.text_area(
                "Your paragraph",
                key="input_text",
                height=135,
                placeholder="Type one or more sentences here (e.g., 'I love machine learning. Natural language processing is')...",
                label_visibility="collapsed",
            )

            # Action toolbar
            act_col1, act_col2, act_col3, act_col4 = st.columns([1.75, 0.9, 0.72, 1.15])
            with act_col1:
                st.button(
                    "✨ Auto-Complete Next 5 Words",
                    type="primary",
                    key="btn_autocomplete",
                    on_click=cb_autocomplete,
                    args=(5,),
                    width="stretch",
                )
            with act_col2:
                st.button(
                    "Add Period .",
                    key="btn_period",
                    on_click=cb_add_period,
                    width="stretch",
                )
            with act_col3:
                st.button(
                    "Clear",
                    key="btn_clear",
                    on_click=cb_clear_input,
                    width="stretch",
                )
            with act_col4:
                fill_backoff = st.toggle(
                    "Pad with Bigram",
                    value=False,
                    help="When a Trigram match returns fewer than 5 words, fill remaining slots with Bigram fallback candidates.",
                )

            # Show auto-complete step trace if present
            render_autocomplete_trace(st.session_state.get("autocomplete_trace", []))

        # Prediction Panel
        current_text = st.session_state["input_text"]
        input_words = tokenize_words(current_text)
        input_sentences = tokenize_sentences(current_text)
        ngram_result = model.predict_next(
            current_text, top_k=5, fill_with_backoff=fill_backoff
        )

        with st.container(border=True):
            st.markdown(
                '<div class="section-title">🎯 Top-5 Next-Word Predictions</div>'
                '<div class="section-caption">'
                'Click any prediction chip below to append that word immediately and advance to the next step.'
                '</div>',
                unsafe_allow_html=True,
            )

            render_method_banner(
                ngram_result,
                word_count=len(input_words),
                sent_count=len(input_sentences),
            )

            if ngram_result.predictions:
                st.markdown(
                    '<div class="mini-label">Click a chip to append word</div>',
                    unsafe_allow_html=True,
                )
                chip_cols = st.columns(len(ngram_result.predictions))
                for idx, (col, pred) in enumerate(zip(chip_cols, ngram_result.predictions)):
                    with col:
                        st.button(
                            f"+ {pred.word} ({pred.probability:.0f}%)",
                            key=f"chip_ngram_{idx}_{pred.word}",
                            on_click=cb_append_word,
                            args=(pred.word,),
                            width="stretch",
                        )

                st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="mini-label">Probability & Frequency Breakdown</div>',
                    unsafe_allow_html=True,
                )
                render_prediction_bars(ngram_result.predictions, is_transformer=False)
            else:
                st.markdown(
                    '<div class="empty-state">'
                    '<strong>No matching continuation found in the current corpus.</strong><br>'
                    'Try adding a sentence containing your last word to the Training Corpus on the right, '
                    'click <strong>Add Period .</strong> to predict a new sentence starter, or pick a starter prompt above.'
                    '</div>',
                    unsafe_allow_html=True,
                )

    with col_corpus:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">📚 Editable Training Corpus</div>'
                '<div class="section-caption">'
                'Pre-loaded with 6 paragraphs (college, software engineering, AI, daily life, data science, teamwork). '
                'Any edit retrains the N-gram tables instantaneously.'
                '</div>',
                unsafe_allow_html=True,
            )

            st.text_area(
                "Training corpus",
                key="corpus_text",
                height=340,
                label_visibility="collapsed",
            )

            c_btn1, c_btn2 = st.columns([1, 1])
            with c_btn1:
                st.button(
                    "↺ Reset Default Corpus",
                    key="btn_reset_corpus",
                    on_click=cb_reset_corpus,
                    width="stretch",
                )
            with c_btn2:
                st.markdown(
                    f'<div style="text-align:right;font-family:\'JetBrains Mono\',monospace;'
                    f'font-size:0.76rem;color:#5EEAD4;padding-top:0.55rem;">'
                    f'● Live · {model.sentence_count} sentences'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown(
                '<div class="section-title">🧠 Backoff Logic</div>'
                '<div class="section-caption">How NextWord Lab picks each prediction:</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="flow-step">'
                '<div class="flow-num">1</div>'
                '<div class="flow-body"><strong>Regex Tokenize:</strong> Split multi-sentence text on '
                '<code>[.!?]</code> and extract lowercase words (keeping contractions like <code>it\'s</code>).</div>'
                '</div>'
                '<div class="flow-step">'
                '<div class="flow-num">2</div>'
                '<div class="flow-body"><strong>Trigram Match:</strong> Check <code>(w₁, w₂)</code> counts. '
                'After a period, context resets to <code>(&lt;s&gt;, &lt;s&gt;)</code> to suggest sentence starters.</div>'
                '</div>'
                '<div class="flow-step">'
                '<div class="flow-num">3</div>'
                '<div class="flow-body"><strong>Bigram Fallback:</strong> If the trigram is unseen, back off to '
                'the last word <code>(w₂,)</code> and compute <code>C(w₂, w) / C(w₂)</code>.</div>'
                '</div>'
                '<div class="flow-step">'
                '<div class="flow-num">4</div>'
                '<div class="flow-body"><strong>Unseen Word:</strong> Report cleanly when neither context appears '
                'before another word in the corpus.</div>'
                '</div>',
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 2: COMPARE WITH TRANSFORMER (distilgpt2)
# ===========================================================================
with tab_compare:
    st.markdown(
        '<div class="section-card">'
        '<div class="section-title">🤖 Classical N-Gram vs. Transformer (<code>distilgpt2</code>)</div>'
        '<div class="section-caption">'
        'Compare exact corpus-frequency probabilities against a pretrained neural language model '
        'running locally with PyTorch. Enabling the toggle loads <code>distilgpt2</code> once (~330 MB download on first use) '
        'and caches it in memory with <code>@st.cache_resource</code>.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    cmp_ctrl1, cmp_ctrl2 = st.columns([1.2, 2.0])
    with cmp_ctrl1:
        tf_enabled = st.toggle(
            "Enable distilgpt2 Transformer comparison",
            key="enable_transformer",
        )
    with cmp_ctrl2:
        current_prompt = st.session_state["input_text"].strip()
        preview_txt = (
            html.escape(current_prompt[-100:])
            if len(current_prompt) > 100
            else html.escape(current_prompt or "(empty input)")
        )
        prefix = "…" if len(current_prompt) > 100 else ""
        st.markdown(
            f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.80rem;'
            f'color:#94A3B8;padding-top:0.2rem;">'
            f'Active prompt: <span style="color:#E2E8F0;">"{prefix}{preview_txt}"</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    left_cmp, right_cmp = st.columns(2, gap="large")

    # Left: Classical N-gram
    with left_cmp:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">⚡ Classical N-Gram Model</div>'
                '<div class="section-caption">Instant local lookup trained on your editable corpus</div>',
                unsafe_allow_html=True,
            )
            cmp_ngram_result = model.predict_next(
                st.session_state["input_text"], top_k=5, fill_with_backoff=False
            )
            render_method_banner(
                cmp_ngram_result,
                word_count=len(tokenize_words(st.session_state["input_text"])),
                sent_count=len(tokenize_sentences(st.session_state["input_text"])),
            )
            if cmp_ngram_result.predictions:
                render_prediction_bars(cmp_ngram_result.predictions, is_transformer=False)
                st.markdown('<div class="mini-label">Append N-gram suggestion</div>', unsafe_allow_html=True)
                nc = st.columns(len(cmp_ngram_result.predictions))
                for idx, (col, pred) in enumerate(zip(nc, cmp_ngram_result.predictions)):
                    with col:
                        st.button(
                            f"+ {pred.word}",
                            key=f"cmp_ng_{idx}_{pred.word}",
                            on_click=cb_append_word,
                            args=(pred.word,),
                            width="stretch",
                        )
            else:
                st.markdown(
                    '<div class="empty-state">No N-gram continuation found for this context. '
                    'Notice how a pretrained Transformer can still generalize!</div>',
                    unsafe_allow_html=True,
                )

    # Right: Hugging Face distilgpt2
    with right_cmp:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">🧠 Hugging Face <code>distilgpt2</code></div>'
                '<div class="section-caption">Pretrained causal Transformer (PyTorch · 82M parameters)</div>',
                unsafe_allow_html=True,
            )

            if not tf_enabled:
                st.markdown(
                    '<div class="info-callout">'
                    '<strong>Transformer comparison is paused.</strong><br>'
                    'Flip the toggle above to load <code>distilgpt2</code> on demand. Keeping it optional ensures '
                    'NextWord Lab launches instantaneously with zero heavy downloads unless you request a comparison.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                available, avail_msg = check_transformer_available()
                if not available:
                    st.markdown(
                        f'<div class="empty-state">'
                        f'<strong>Missing optional dependencies</strong><br>{html.escape(avail_msg)}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                elif not st.session_state["input_text"].strip():
                    st.markdown(
                        '<div class="info-callout">Type at least one word in the <strong>N-gram Predictor</strong> tab to run <code>distilgpt2</code>.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    try:
                        tokenizer, tf_model, device = get_transformer_bundle()
                        tf_preds, latency_ms = predict_with_transformer(
                            st.session_state["input_text"],
                            tokenizer,
                            tf_model,
                            device=device,
                            top_k=5,
                        )
                        st.markdown(
                            f'<div class="method-banner">'
                            f'<div class="method-banner-left">'
                            f'<span class="method-badge badge-transformer">◆ distilgpt2 ({html.escape(device.upper())})</span>'
                            f'<span class="context-pill">full prompt attention</span>'
                            f'</div>'
                            f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.78rem;color:#94A3B8;">'
                            f'{latency_ms:.0f} ms inference'
                            f'</div>'
                            f'<div class="method-note">'
                            f'Attends across all words in your multi-sentence paragraph — not just the last 1–2 words.'
                            f'</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if tf_preds:
                            render_prediction_bars(tf_preds, is_transformer=True)
                            st.markdown('<div class="mini-label">Append Transformer suggestion</div>', unsafe_allow_html=True)
                            tc = st.columns(len(tf_preds))
                            for idx, (col, pred) in enumerate(zip(tc, tf_preds)):
                                with col:
                                    st.button(
                                        f"+ {pred.word}",
                                        key=f"cmp_tf_{idx}_{pred.word}",
                                        on_click=cb_append_word,
                                        args=(pred.word,),
                                        width="stretch",
                                    )
                        else:
                            st.markdown(
                                '<div class="empty-state">No clean word tokens found in top logits for this input.</div>',
                                unsafe_allow_html=True,
                            )
                    except Exception as exc:  # pragma: no cover - runtime safety
                        st.markdown(
                            f'<div class="empty-state">'
                            f'<strong>Could not load or run <code>distilgpt2</code>.</strong><br>'
                            f'Error: <code>{html.escape(str(exc))}</code><br><br>'
                            f'If this is a first-time download error, check your internet connection or Hugging Face access. '
                            f'The classical N-gram model continues to work normally.'
                            f'</div>',
                            unsafe_allow_html=True,
                        )


# ===========================================================================
# TAB 3: CORPUS & MODEL INSPECTOR
# ===========================================================================
with tab_inspector:
    st.markdown(
        '<div class="section-card">'
        '<div class="section-title">📊 Corpus & N-Gram Inspector</div>'
        '<div class="section-caption">'
        'Inspect the exact frequency tables learned from your training corpus — great for verifying '
        'why specific words receive higher probability scores during a demo.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    ins_col1, ins_col2, ins_col3 = st.columns(3, gap="medium")

    with ins_col1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Top Unigrams</div>', unsafe_allow_html=True)
            uni_data = model.top_unigrams(12)
            if uni_data:
                uni_df = pd.DataFrame(uni_data, columns=["Word", "Count"])
                st.dataframe(uni_df, hide_index=True, width="stretch")
            else:
                st.info("Corpus is empty.")

    with ins_col2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Top Bigrams</div>', unsafe_allow_html=True)
            bi_data = model.top_bigrams(12)
            if bi_data:
                bi_df = pd.DataFrame(bi_data, columns=["Bigram", "Count"])
                st.dataframe(bi_df, hide_index=True, width="stretch")
            else:
                st.info("Add at least one two-word sentence.")

    with ins_col3:
        with st.container(border=True):
            st.markdown('<div class="section-title">Top Trigrams</div>', unsafe_allow_html=True)
            tri_data = model.top_trigrams(12)
            if tri_data:
                tri_df = pd.DataFrame(tri_data, columns=["Trigram", "Count"])
                st.dataframe(tri_df, hide_index=True, width="stretch")
            else:
                st.info("Add at least one three-word sentence.")

    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Sentence Tokenization Preview (First 6 Sentences)</div>'
            '<div class="section-caption">Shows regex-tokenized lowercase sentences with start-of-sentence padding <code>&lt;s&gt; &lt;s&gt;</code>.</div>',
            unsafe_allow_html=True,
        )
        preview_rows = []
        for idx, tokens in enumerate(model.sentences[:6], start=1):
            preview_rows.append(
                {
                    "#": idx,
                    "Length": len(tokens),
                    "Tokenized Sequence": f"<s> <s> {' '.join(tokens)}",
                }
            )
        if preview_rows:
            st.dataframe(pd.DataFrame(preview_rows), hide_index=True, width="stretch")
        else:
            st.info("No tokenized sentences available.")
