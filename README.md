# NextWord Lab ✨

**NextWord Lab** is an interactive NLP mini-project for **multi-sentence next-word prediction** built with **Python** and **Streamlit**. It pairs an instant, editable classical **Trigram N-gram model with Bigram backoff** against an optional Hugging Face **`distilgpt2` Transformer** comparison tab, all wrapped in a custom dark-themed interface.

---

## 🎥 Demo Video

> **Google Drive Demo Link (Placeholder):**  
> [▶ Watch NextWord Lab Demo Video on Google Drive](https://drive.google.com/file/d/YOUR_VIDEO_ID_HERE/view?usp=sharing)
>
> *(Replace `YOUR_VIDEO_ID_HERE` with your uploaded Google Drive share link and set access to "Anyone with the link can view".)*

---

## 🚀 Key Features

- **Classical N-gram Engine (Instant, Zero Downloads)**
  - Regex tokenization (`[a-zA-Z]+(?:'[a-zA-Z]+)?`) that cleanly handles punctuation and contractions (`don't`, `it's`, `we're`).
  - Sentence-boundary-aware **Trigram model with Bigram backoff** trained live on your editable corpus.
  - Multi-sentence context awareness: uses the last 1–2 words of your *active* sentence, and detects sentence endings (`.`, `!`, `?`) to predict new sentence starters from `("<s>", "<s>")`.
- **Interactive Prediction Experience**
  - Pre-loaded **6-paragraph training corpus** covering college life, software engineering, AI/NLP, daily routines, data science, and teamwork.
  - **5 clickable starter prompt buttons** to test different domains immediately.
  - **Clickable Top-5 prediction chips** powered by Streamlit `on_click` session state callbacks — instant single-click appending with zero double-click bugs.
  - **Auto-Complete Next 5 Words** button that iteratively predicts and appends up to 5 words with a step-by-step trace strip.
  - Clear method badges showing **Trigram match**, **Bigram fallback**, or **Unseen word**, plus each word's probability percentage and frequency count (`count / total`).
- **Optional Transformer Comparison (`distilgpt2`)**
  - Dedicated **Compare with Transformer** tab with an on-demand toggle.
  - Side-by-side comparison of corpus-frequency probabilities vs. pretrained neural attention (`distilgpt2`, PyTorch).
  - Lazy loading, `@st.cache_resource` caching, inference latency display, and graceful error handling if `torch`/`transformers` aren't installed or offline.
- **Corpus & Model Inspector**
  - View Top Unigrams, Bigrams, Trigrams, and a tokenized sentence preview table to explain model behavior during demos.
- **Custom Dark-Theme UI**
  - Deep slate/charcoal palette (`#0B0F19`), vibrant electric indigo (`#6366F1`) and teal (`#14B8A6`) accents, Google Fonts (`Space Grotesk`, `Inter`, `JetBrains Mono`), probability bars, and card-style containers.

---

## 🧠 How the N-gram Backoff Works

NextWord Lab uses **Maximum Likelihood Estimation (MLE)** with classical **Trigram → Bigram backoff**:

1. **Regex Sentence & Word Tokenization**  
   Input text is split into sentences on `[.!?]+`. Each sentence is tokenized into lowercase words (preserving apostrophes inside contractions) and padded at the start with two boundary tokens: `<s> <s>`.

2. **Context Extraction**  
   - If the input is empty or ends with `.`, `!`, or `?` → context is `("<s>", "<s>")` (predicts sentence starters).
   - If the active sentence has 1 word `w` → context is `("<s>", w)`.
   - Otherwise → context is `(w₁, w₂)`, the last two words of the active sentence.

3. **Probability Lookup & Backoff**

```mermaid
flowchart TD
    A["Multi-Sentence Input"] --> B["Regex Tokenize & Extract Last 1-2 Words (w₁, w₂)"]
    B --> C{"Is (w₁, w₂) in Trigram Table?"}
    C -- Yes --> D["Trigram Match: P(w | w₁, w₂) = C(w₁, w₂, w) / C(w₁, w₂)"]
    C -- No --> E{"Is (w₂,) in Bigram Table?"}
    E -- Yes --> F["Bigram Fallback: P(w | w₂) = C(w₂, w) / C(w₂)"]
    E -- No --> G["Unseen Word (no continuation in corpus)"]
```

- When **Pad with Bigram** is toggled on in the UI, if a Trigram match returns fewer than 5 words, remaining slots are filled with non-duplicate Bigram fallback words (explicitly tagged as `Bigram`).
- When **Auto-Complete Next 5 Words** runs, it iteratively picks the top-1 prediction, avoids repeating the exact previous word when another candidate exists, and appends each word cleanly (with smart capitalization after periods).

---

## 📁 Project Structure

```text
next_word_prediction/
├── app.py              # Streamlit UI, custom dark CSS, callbacks, and tabs
├── nlp_engine.py       # Regex tokenizer, NGramModel, starter data, optional distilgpt2 helper
├── requirements.txt    # Python dependencies (core + commented optional Transformer deps)
└── README.md           # Project overview, backoff explanation, setup guide, demo placeholder
```

---

## 💻 Setup & Run Instructions (Windows / VS Code PowerShell)

1. **Open the project folder in VS Code** and open a **PowerShell** terminal (`Ctrl + ~`).

2. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script activation, run: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and retry.)*

3. **Install core dependencies** (lightweight & fast — no model download):
   ```powershell
   pip install -r requirements.txt
   ```

4. *(Optional)* **Enable Hugging Face `distilgpt2` comparison tab**:
   ```powershell
   pip install torch transformers
   ```
   *(The first time you flip the toggle inside the **Compare with Transformer** tab, `distilgpt2` (~330 MB) downloads once and is cached.)*

5. **Run the Streamlit app**:
   ```powershell
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## 🛠 Troubleshooting

- **App opens without `distilgpt2`:** Completely expected until you flip the toggle on the **Compare with Transformer** tab. If you see a missing-package message, run `pip install torch transformers`.
- **Unseen word badge appears:** Your last word doesn't precede another word in the current training corpus. Add a sentence containing that word in the **Editable Training Corpus** panel and predictions will update immediately.
- **No double-click issues:** Every prompt chip, prediction chip, period button, clear button, reset button, and auto-complete button uses Streamlit `on_click` callbacks that update `st.session_state` *before* widgets render.
