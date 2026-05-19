"""
╔══════════════════════════════════════════════════════════╗
║          UNIVERSAL TEXT FILE Q&A CHATBOT                 ║
║  Ask anything — answers come strictly from your text     ║
╚══════════════════════════════════════════════════════════╝

Packages used:
    nltk, scikit-learn, numpy,
    sentence-transformers, transformers, torch

Install all dependencies:
    pip install nltk scikit-learn numpy sentence-transformers transformers torch

Run:
    python textqa_chatbot.py                        # prompts for file path
whi """

import os
import re
import sys
import math
import time
import argparse
import warnings
import numpy as np
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# NLTK SETUP
# ─────────────────────────────────────────────────────────────────────────────

import nltk
for pkg in ("punkt", "stopwords", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}" if pkg != "stopwords" else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.tokenize import sent_tokenize
from nltk.corpus   import stopwords as nltk_stopwords

STOPWORDS = set(nltk_stopwords.words("english"))


# ─────────────────────────────────────────────────────────────────────────────
# 1.  TEXT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_file(path: str) -> str:
    """Load any .txt file regardless of size."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: '{path}'")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  📄  File : {os.path.basename(path)}  ({size_mb:.2f} MB)")
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # normalise whitespace
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    print(f"  📝  Characters loaded : {len(text):,}")
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SMART CHUNKING  (handles any file size)
# ─────────────────────────────────────────────────────────────────────────────

def make_chunks(text: str, chunk_words: int = 150, overlap_words: int = 50) -> list:
    """
    Split text into overlapping word-window chunks.
    - chunk_words  : words per chunk  (default 150)
    - overlap_words: words shared between consecutive chunks (default 50)
    Overlap ensures answers that straddle a boundary are not missed.
    Works for files of any size.
    """
    words  = text.split()
    step   = chunk_words - overlap_words
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_words])
        if len(chunk.strip()) > 30:          # skip tiny trailing chunks
            chunks.append(chunk)
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SEMANTIC INDEX  (sentence-transformers + numpy)
# ─────────────────────────────────────────────────────────────────────────────

def build_index(chunks: list):
    """
    Encode all chunks into dense vectors.
    Uses 'all-MiniLM-L6-v2'  (~80 MB, fast & accurate).
    Embeddings are kept as a numpy float32 matrix for fast cosine search.
    """
    from sentence_transformers import SentenceTransformer

    print(f"\n  🔢  Building semantic index over {len(chunks):,} chunks …")
    t0    = time.time()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # encode in batches — works even for very large files
    batch       = 128
    all_embeds  = []
    for start in range(0, len(chunks), batch):
        batch_chunks = chunks[start : start + batch]
        emb = model.encode(batch_chunks, convert_to_numpy=True,
                           show_progress_bar=False)
        all_embeds.append(emb)
        done = min(start + batch, len(chunks))
        pct  = done / len(chunks) * 100
        print(f"    encoded {done:>6,}/{len(chunks):,}  ({pct:.0f}%)", end="\r")

    embeddings = np.vstack(all_embeds).astype("float32")
    # L2-normalise rows → dot product == cosine similarity
    norms      = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms      = np.where(norms == 0, 1, norms)
    embeddings = embeddings / norms

    print(f"\n  ✅  Index ready  ({time.time()-t0:.1f}s, "
          f"shape {embeddings.shape})")
    return model, embeddings


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RETRIEVAL  (sklearn cosine + numpy argsort)
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_context(question: str, model, embeddings: np.ndarray,
                     chunks: list, top_k: int = 7) -> tuple:
    """
    Encode the question, compute cosine similarity against all chunk
    embeddings, and return the top_k most relevant passages.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    q_emb  = model.encode([question], convert_to_numpy=True).astype("float32")
    q_emb /= max(np.linalg.norm(q_emb), 1e-9)

    scores  = cosine_similarity(q_emb, embeddings).flatten()
    top_idx = scores.argsort()[::-1][:top_k]
    top_chunks  = [chunks[i] for i in top_idx]
    top_scores  = [float(scores[i]) for i in top_idx]

    context = " ".join(top_chunks)
    return context, top_scores


# ─────────────────────────────────────────────────────────────────────────────
# 5.  ANSWER EXTRACTION  (transformers RoBERTa QA)
# ─────────────────────────────────────────────────────────────────────────────

_QA_PIPELINE = None

def load_qa_model():
    """Load the QA pipeline once and cache globally."""
    global _QA_PIPELINE
    if _QA_PIPELINE is not None:
        return
    from transformers import pipeline
    print("\n  🤖  Loading QA model  (deepset/roberta-base-squad2, ~500 MB) …")
    _QA_PIPELINE = pipeline(
        "question-answering",
        model    = "deepset/roberta-base-squad2",
        tokenizer= "deepset/roberta-base-squad2",
    )
    print("  ✅  QA model ready.\n")


def extract_answer(question: str, context: str) -> tuple:
    """
    Run the HuggingFace QA model on context (max 512 tokens per window).
    Handles long context by sliding-window over the text.
    Returns (answer_string, confidence_percent).
    """
    # Trim context to model's safe limit (~3500 chars ≈ 512 tokens)
    MAX_CHARS = 3500

    # If context fits, run once
    if len(context) <= MAX_CHARS:
        result = _QA_PIPELINE(question=question, context=context)
        return result["answer"], round(result["score"] * 100, 1)

    # Sliding window over long context
    windows     = []
    step        = MAX_CHARS - 200        # 200-char overlap
    for start in range(0, len(context), step):
        windows.append(context[start : start + MAX_CHARS])

    best_answer, best_score = "", 0.0
    for window in windows:
        try:
            res = _QA_PIPELINE(question=question, context=window)
            if res["score"] > best_score:
                best_score  = res["score"]
                best_answer = res["answer"]
        except Exception:
            continue

    return best_answer, round(best_score * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FALLBACK  (nltk sentence-level keyword match)
#     Used when confidence is very low
# ─────────────────────────────────────────────────────────────────────────────

def nltk_fallback(question: str, context: str) -> str:
    """
    Pure NLTK keyword overlap: return the sentence in context
    that shares the most content-words with the question.
    """
    q_words = {
        w.lower() for w in re.findall(r'\w+', question)
        if w.lower() not in STOPWORDS and len(w) > 2
    }
    sentences  = sent_tokenize(context)
    best, bscore = sentences[0], -1
    for sent in sentences:
        s_words = {w.lower() for w in re.findall(r'\w+', sent)}
        score   = len(q_words & s_words)
        if score > bscore:
            bscore = score
            best   = sent
    return best


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN QA FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 15.0   # % — below this, show fallback answer

def answer_question(question: str, model, embeddings, chunks) -> dict:
    """
    Full pipeline:
      question → semantic retrieval → RoBERTa extraction → answer
    """
    context, scores = retrieve_context(question, model, embeddings, chunks)
    answer, conf    = extract_answer(question, context)

    # if model is uncertain, enrich with NLTK keyword sentence
    if conf < CONFIDENCE_THRESHOLD:
        fallback = nltk_fallback(question, context)
        answer   = fallback
        note     = "⚠ Low confidence — showing best matching sentence."
    else:
        note = ""

    return {
        "answer"    : answer,
        "confidence": conf,
        "note"      : note,
        "top_scores": [round(s, 3) for s in scores[:3]],
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CHATBOT LOOP
# ─────────────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════╗
║          UNIVERSAL TEXT FILE Q&A CHATBOT  🤖             ║
║  Answers come strictly from your loaded text file.       ║
╠══════════════════════════════════════════════════════════╣
║  Commands:                                               ║
║    quit / exit  →  exit the chatbot                      ║
║    info         →  show loaded file info                 ║
╚══════════════════════════════════════════════════════════╝
"""

def chatbot(file_path: str):
    print(BANNER)

    # ── load & index ──────────────────────────────────────────
    print("  Step 1/3 : Loading text file …")
    text   = load_file(file_path)

    print("\n  Step 2/3 : Chunking text …")
    chunks = make_chunks(text, chunk_words=150, overlap_words=50)
    print(f"  📦  Total chunks : {len(chunks):,}")

    print("\n  Step 3/3 : Building semantic index …")
    emb_model, embeddings = build_index(chunks)

    load_qa_model()

    file_info = (
        f"File     : {os.path.basename(file_path)}\n"
        f"  Size   : {os.path.getsize(file_path)/1024:.1f} KB\n"
        f"  Chars  : {len(text):,}\n"
        f"  Chunks : {len(chunks):,}"
    )

    print("\n" + "─"*56)
    print("  ✅  Ready!  Start asking questions.\n")

    # ── chat loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input("  You  : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Goodbye! 👋\n")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye", "q"):
            print("\n  Bot  : Goodbye! 👋\n")
            break

        if user_input.lower() == "info":
            print(f"\n  📄  {file_info}\n")
            continue

        # ── get answer ────────────────────────────────────────
        try:
            result = answer_question(
                user_input, emb_model, embeddings, chunks
            )
        except Exception as e:
            print(f"\n  Bot  : ❌ Error — {e}\n")
            continue

        print(f"\n  Bot  : {result['answer']}")
        print(f"         (confidence: {result['confidence']}%", end="")
        if result["note"]:
            print(f"  |  {result['note']}", end="")
        print(")\n")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Universal Text File Q&A Chatbot"
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to your .txt file (will prompt if not provided)"
    )
    args = parser.parse_args()

    if args.file:
        file_path = args.file
    else:
        print(BANNER)
        file_path = input("  Enter path to your text file: ").strip().strip('"').strip("'")

    chatbot(file_path)