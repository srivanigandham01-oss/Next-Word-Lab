"""Core NLP engine for NextWord Lab.

Provides:
- Regex sentence and word tokenization
- Trigram N-gram language model with Bigram backoff
- Multi-sentence context extraction (respects sentence boundaries)
- Iterative auto-completion helper
- Optional Hugging Face `distilgpt2` (PyTorch) next-word predictor
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BOS = "<s>"  # Start-of-sentence boundary marker
EOS = "</s>"  # End-of-sentence boundary marker

# Regex patterns for clean tokenization
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
WORD_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
ENDS_WITH_BOUNDARY_RE = re.compile(r"[.!?]+\s*$")

# Pre-loaded realistic multi-sentence training corpus (6 paragraphs)
DEFAULT_CORPUS = """College life is a great time to learn new skills and build strong friendships. In the morning, students walk to the campus library to study for upcoming exams and finish their assignments. Our professor always encourages us to ask good questions in the classroom and work together on group projects. After lectures, we meet at the campus cafe to drink coffee, share notes, and plan our weekend activities. Learning in college becomes much easier when you manage your time well and stay curious every single day. On busy weekdays, I like to study in the quiet reading room, review lecture slides, and prepare for quizzes. Many students also like to collaborate on club projects, attend guest talks, and practice coding together.

Modern software engineering relies on clean code, clear documentation, and automated testing. Developers use version control systems to track changes, review pull requests, and ship features quickly. When we build a web application, we focus on fast performance, simple design, and reliable security. Good tools help the team solve complex problems without wasting hours on repetitive debugging tasks. Every successful software product starts with a clear goal and steady iteration based on real user feedback. Before deploying updates, engineers focus on automated tests, clear error handling, and smooth rollbacks. Strong teams also focus on user feedback, readable code, and maintainable system architecture.

Artificial intelligence is transforming the way people write, search, and learn new information. Machine learning models study large collections of text to recognize common patterns and predict the next word. Natural language processing combines linguistics and computer science so computers can understand human language. In classical NLP, an N-gram model uses simple frequency counts to estimate word probabilities very quickly. Modern transformer models use deep neural networks and attention mechanisms to capture long-range context across sentences. Today, AI assistants help people write drafts, summarize articles, and brainstorm creative ideas. Research shows that people often want to learn faster, explore tools, and build useful applications with AI.

Daily life feels calmer when you start the morning with a clear plan and a short to-do list. I like to drink a glass of water, take a quick walk outside, and read a few pages of a good book. During the afternoon, taking short breaks helps you stay focused and avoid feeling tired at your desk. In the evening, cooking a healthy meal with fresh ingredients is a wonderful way to relax after a busy day. Getting enough sleep each night improves your memory, boosts your mood, and gives you energy for tomorrow. On weekends, I like to cook dinner, call my family, and watch a movie with close friends. Before bed, I like to write down three small wins and plan what to focus on the next morning.

Data science projects begin with gathering clean data from reliable sources and exploring key trends. Researchers visualize distributions, remove noisy outliers, and test their ideas using simple baseline models. Before choosing a complex algorithm, it is smart to measure accuracy, latency, and how easy the results are to explain. Clear charts and honest metrics help stakeholders understand what the model actually learned from the data. Sharing reproducible notebooks and documented code makes every research project much more valuable to the community. Teams often explore new tools to analyze data, build dashboards, and validate experiments quickly.

Team collaboration works best when everyone communicates openly and shares progress early. During a project sprint, we set clear milestones, divide the work fairly, and help each other solve blockers. Presenting a working demo is the best way to show how an idea solves a real problem in practice. Students who practice building small projects every week gain strong confidence for technical interviews. When we review a draft, we want to build better habits, learn faster, and deliver work on time. Over time, consistent effort and thoughtful feedback turn small experiments into impressive portfolio projects."""

# Clickable starter prompts showcasing rich Top-5 Trigram matches and Bigram fallback
STARTER_PROMPTS: List[Dict[str, str]] = [
    {
        "label": "🎓 College & Life",
        "text": "We finished our exams on Friday. Now I like to",
    },
    {
        "label": "💻 Software Eng",
        "text": "When we build a web application, we focus on",
    },
    {
        "label": "🤖 AI & Writing",
        "text": "Artificial intelligence is transforming how we learn. We want to",
    },
    {
        "label": "🧭 New Sentence",
        "text": "Daily life feels calmer with a clear plan.",
    },
    {
        "label": "◐ Bigram Demo",
        "text": "Exploring unfamiliar ideas in",
    },
]


@dataclass(frozen=True)
class Prediction:
    """Represents a single next-word candidate."""

    word: str
    probability: float  # Percentage in [0.0, 100.0]
    count: Optional[int]  # Corpus frequency count (None for Transformer)
    total: Optional[int]  # Denominator context count (None for Transformer)
    source: str  # "Trigram match", "Bigram fallback", or "distilgpt2"


@dataclass
class PredictionResult:
    """Result bundle returned by NGramModel.predict_next."""

    predictions: List[Prediction] = field(default_factory=list)
    method: str = "Unseen word"  # "Trigram match" | "Bigram fallback" | "Unseen word"
    context_tokens: Tuple[str, ...] = ()
    context_label: str = ""
    is_sentence_start: bool = False
    context_total: int = 0
    note: str = ""


@dataclass
class AutoCompleteStep:
    """Tracks one step taken during iterative auto-completion."""

    step: int
    word: str
    probability: float
    count: int
    total: int
    method: str


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase word tokens using regex, keeping contractions."""
    return [match.group(0).lower() for match in WORD_TOKEN_RE.finditer(text)]


def tokenize_sentences(text: str) -> List[List[str]]:
    """Split text into sentences and regex-tokenize each non-empty sentence."""
    sentences: List[List[str]] = []
    for raw_sentence in SENTENCE_SPLIT_RE.split(text):
        tokens = tokenize_words(raw_sentence)
        if tokens:
            sentences.append(tokens)
    return sentences


def extract_context(text: str) -> Tuple[str, str, bool]:
    """Extract the last 2 context tokens for multi-sentence prediction.

    Returns:
        (prev_2, prev_1, is_sentence_start)
        where `is_sentence_start` is True when the input is empty or ends
        with sentence-ending punctuation (`.`, `!`, `?`).
    """
    stripped = text.strip()
    if not stripped or ENDS_WITH_BOUNDARY_RE.search(text):
        return (BOS, BOS, True)

    sentences = tokenize_sentences(stripped)
    if not sentences:
        return (BOS, BOS, True)

    last_sentence = sentences[-1]
    if len(last_sentence) == 1:
        return (BOS, last_sentence[0], False)
    return (last_sentence[-2], last_sentence[-1], False)


def append_word_smart(text: str, word: str) -> str:
    """Append a predicted word to text with natural spacing and capitalization."""
    clean_word = word.strip()
    if not clean_word:
        return text

    stripped = text.strip()
    if not stripped:
        return clean_word[0].upper() + clean_word[1:]

    if ENDS_WITH_BOUNDARY_RE.search(text):
        capitalized = clean_word[0].upper() + clean_word[1:]
        return f"{text.rstrip()} {capitalized}"

    # Avoid double spaces when the text already ends with whitespace
    if text.endswith(" "):
        return f"{text}{clean_word}"
    return f"{text} {clean_word}"


def format_token(token: str) -> str:
    """Pretty-format boundary markers for UI display."""
    if token == BOS:
        return "<s>"
    if token == EOS:
        return "</s>"
    return token


class NGramModel:
    """Classical Trigram language model with Bigram backoff.

    Trained on sentence-bounded word tokens using regex tokenization.
    Probabilities use Maximum Likelihood Estimation (MLE):
        P(w | w1, w2) = C(w1, w2, w) / C(w1, w2)     [Trigram]
        P(w | w2)     = C(w2, w) / C(w2)             [Bigram backoff]
    """

    def __init__(self) -> None:
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.trigram_counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.sentence_count: int = 0
        self.total_tokens: int = 0
        self.vocab_size: int = 0
        self.unique_bigrams: int = 0
        self.unique_trigrams: int = 0
        self.sentences: List[List[str]] = []

    def train(self, corpus: str) -> "NGramModel":
        """Fit unigram, bigram, and trigram frequency tables from text."""
        self.unigram_counts.clear()
        self.bigram_counts.clear()
        self.trigram_counts.clear()

        self.sentences = tokenize_sentences(corpus)
        self.sentence_count = len(self.sentences)
        self.total_tokens = 0

        for tokens in self.sentences:
            self.total_tokens += len(tokens)
            self.unigram_counts.update(tokens)

            # Pad start of sentence with two BOS markers so sentence starters
            # and second words also benefit from trigram context.
            padded = [BOS, BOS, *tokens]
            for i in range(2, len(padded)):
                w1, w2, target = padded[i - 2], padded[i - 1], padded[i]
                self.bigram_counts[w2][target] += 1
                self.trigram_counts[(w1, w2)][target] += 1

        self.vocab_size = len(self.unigram_counts)
        self.unique_bigrams = sum(len(c) for c in self.bigram_counts.values())
        self.unique_trigrams = sum(len(c) for c in self.trigram_counts.values())
        return self

    def predict_next(
        self,
        text: str,
        top_k: int = 5,
        fill_with_backoff: bool = False,
    ) -> PredictionResult:
        """Predict the Top-K next words for the given multi-sentence text.

        Args:
            text: Current input text (single or multiple sentences).
            top_k: Maximum number of next-word suggestions to return.
            fill_with_backoff: When True and a trigram match yields fewer than
                `top_k` candidates, append non-duplicate bigram candidates
                (clearly tagged as "Bigram fallback").
        """
        w1, w2, is_start = extract_context(text)
        context_tokens = (w1, w2)
        context_label = f"({format_token(w1)}, {format_token(w2)})"

        if self.total_tokens == 0:
            return PredictionResult(
                predictions=[],
                method="Unseen word",
                context_tokens=context_tokens,
                context_label=context_label,
                is_sentence_start=is_start,
                context_total=0,
                note="The training corpus is empty. Add some sentences to train the model.",
            )

        # 1. Primary lookup: Trigram match (w1, w2) -> w
        trigram_candidates = self.trigram_counts.get((w1, w2))
        if trigram_candidates:
            total = sum(trigram_candidates.values())
            top_items = trigram_candidates.most_common(top_k)
            predictions = [
                Prediction(
                    word=word,
                    probability=(count / total) * 100.0,
                    count=count,
                    total=total,
                    source="Trigram match",
                )
                for word, count in top_items
            ]

            note = (
                "Sentence boundary detected — predicting sentence starters from <s> <s>."
                if is_start
                else f"Exact trigram context '{format_token(w1)} {format_token(w2)}' found ({total} occurrences)."
            )

            # Optional fill with unseen bigram candidates for richer suggestions
            if fill_with_backoff and len(predictions) < top_k and w2 in self.bigram_counts:
                seen_words = {p.word for p in predictions}
                bigram_counter = self.bigram_counts[w2]
                bigram_total = sum(bigram_counter.values())
                extras = 0
                for word, count in bigram_counter.most_common():
                    if word in seen_words:
                        continue
                    predictions.append(
                        Prediction(
                            word=word,
                            probability=(count / bigram_total) * 100.0,
                            count=count,
                            total=bigram_total,
                            source="Bigram fallback",
                        )
                    )
                    seen_words.add(word)
                    extras += 1
                    if len(predictions) >= top_k:
                        break
                if extras:
                    note += f" Filled {extras} extra slot(s) using Bigram backoff on '{format_token(w2)}'."

            return PredictionResult(
                predictions=predictions,
                method="Trigram match",
                context_tokens=context_tokens,
                context_label=context_label,
                is_sentence_start=is_start,
                context_total=total,
                note=note,
            )

        # 2. Secondary lookup: Bigram fallback (w2) -> w
        bigram_candidates = self.bigram_counts.get(w2)
        if bigram_candidates:
            total = sum(bigram_candidates.values())
            top_items = bigram_candidates.most_common(top_k)
            predictions = [
                Prediction(
                    word=word,
                    probability=(count / total) * 100.0,
                    count=count,
                    total=total,
                    source="Bigram fallback",
                )
                for word, count in top_items
            ]
            return PredictionResult(
                predictions=predictions,
                method="Bigram fallback",
                context_tokens=(w2,),
                context_label=f"({format_token(w2)},)",
                is_sentence_start=is_start,
                context_total=total,
                note=(
                    f"Trigram '{format_token(w1)} {format_token(w2)}' was unseen — "
                    f"backed off to bigram '{format_token(w2)}' ({total} occurrences)."
                ),
            )

        # 3. Unseen word: neither trigram nor bigram context exists in corpus
        return PredictionResult(
            predictions=[],
            method="Unseen word",
            context_tokens=context_tokens,
            context_label=context_label,
            is_sentence_start=is_start,
            context_total=0,
            note=(
                f"Neither trigram '{format_token(w1)} {format_token(w2)}' nor word "
                f"'{format_token(w2)}' appears before another word in the corpus. "
                "Try editing the corpus or choosing a starter prompt."
            ),
        )

    def auto_complete(
        self, text: str, n_words: int = 5
    ) -> Tuple[str, List[AutoCompleteStep]]:
        """Iteratively predict and append up to `n_words` next words.

        Avoids immediate identical word repetition when another candidate exists.
        """
        current_text = text
        steps: List[AutoCompleteStep] = []

        for step_idx in range(1, n_words + 1):
            result = self.predict_next(current_text, top_k=5, fill_with_backoff=False)
            if not result.predictions:
                break

            tokens = tokenize_words(current_text)
            last_word = tokens[-1] if tokens and not ENDS_WITH_BOUNDARY_RE.search(current_text) else None

            # Pick the top candidate, skipping an immediate self-repeat if possible
            chosen = result.predictions[0]
            if last_word and chosen.word == last_word and len(result.predictions) > 1:
                chosen = result.predictions[1]

            current_text = append_word_smart(current_text, chosen.word)
            steps.append(
                AutoCompleteStep(
                    step=step_idx,
                    word=chosen.word,
                    probability=chosen.probability,
                    count=chosen.count or 0,
                    total=chosen.total or 0,
                    method=result.method,
                )
            )

        return current_text, steps

    def top_unigrams(self, n: int = 12) -> List[Tuple[str, int]]:
        """Return the `n` most frequent words in the corpus."""
        return self.unigram_counts.most_common(n)

    def top_bigrams(self, n: int = 12) -> List[Tuple[str, int]]:
        """Return the `n` most frequent real-word bigrams (excluding <s>)."""
        pairs: Counter[str] = Counter()
        for w1, counter in self.bigram_counts.items():
            if w1 == BOS:
                continue
            for w2, count in counter.items():
                pairs[f"{w1} {w2}"] = count
        return pairs.most_common(n)

    def top_trigrams(self, n: int = 12) -> List[Tuple[str, int]]:
        """Return the `n` most frequent real-word trigrams (excluding <s>)."""
        triples: Counter[str] = Counter()
        for (w1, w2), counter in self.trigram_counts.items():
            if w1 == BOS or w2 == BOS:
                continue
            for w3, count in counter.items():
                triples[f"{w1} {w2} {w3}"] = count
        return triples.most_common(n)


def check_transformer_available() -> Tuple[bool, str]:
    """Check whether PyTorch and Hugging Face Transformers are importable."""
    missing = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")
    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append("transformers")

    if missing:
        pkg_list = " ".join(missing)
        return (
            False,
            f"Optional package(s) not installed: {pkg_list}. "
            f"Run `pip install {pkg_list}` to enable distilgpt2 comparison.",
        )
    return True, "Ready"


def load_distilgpt2():
    """Load and return (tokenizer, model) for Hugging Face `distilgpt2`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    # Explicitly verify CPU/GPU placement cleanly
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


def predict_with_transformer(
    text: str,
    tokenizer,
    model,
    device: str = "cpu",
    top_k: int = 5,
) -> Tuple[List[Prediction], float]:
    """Predict Top-K readable next words using a cached `distilgpt2` model.

    Returns:
        (predictions, latency_ms)
    """
    import torch

    prompt = text.strip()
    if not prompt:
        return [], 0.0

    start_time = time.perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        next_token_logits = outputs.logits[0, -1, :]
        probs = torch.softmax(next_token_logits, dim=-1)

    # Pull a wider pool so we can keep clean whole-word tokens (no blank/control tokens)
    candidate_k = min(60, probs.shape[0])
    top_probs, top_indices = torch.topk(probs, candidate_k)

    predictions: List[Prediction] = []
    seen: set[str] = set()
    for prob_tensor, idx_tensor in zip(top_probs, top_indices):
        raw_token = tokenizer.decode([int(idx_tensor.item())])
        cleaned = raw_token.strip()
        # Keep readable alphabetic words (or contractions) and avoid duplicates
        if not cleaned or not re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", cleaned):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        predictions.append(
            Prediction(
                word=cleaned,
                probability=float(prob_tensor.item()) * 100.0,
                count=None,
                total=None,
                source="distilgpt2",
            )
        )
        if len(predictions) >= top_k:
            break

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return predictions, elapsed_ms
