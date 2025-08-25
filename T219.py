# app.py
# Core chatbot-style AI platform with continual learning, review workflow,
# auto-approval by confidence threshold, and long-term memory on SQLite.
# Minimal CPU-friendly prototype; swap heuristics with real LLM/RAG as you grow.

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Literal
from datetime import datetime
import sqlite3
import os
import threading
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = os.environ.get("AI_CORE_DB", "./ai_core.db")
MODEL_PATH = os.environ.get("AI_CORE_TFIDF", "./tfidf.pkl")

app = FastAPI(title="Core Chatbot AI API",
              description="Chat-first AI brain with memory + review + auto-learn",
              version="0.1.0")

########################################
# Database setup
########################################

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    summary TEXT,
    confidence REAL DEFAULT 0.0,
    status TEXT CHECK(status IN ('pending','approved','auto','rejected')) NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);
"""

with db() as conn:
    conn.executescript(SCHEMA)
    # Defaults
    conn.execute("INSERT OR IGNORE INTO settings(key,value) VALUES('mode','strict')")
    conn.execute("INSERT OR IGNORE INTO settings(key,value) VALUES('confidence_threshold','0.9')")
    conn.commit()

########################################
# Simple models
########################################

class ChatIn(BaseModel):
    message: str
    top_k: int = 5

class LearnIn(BaseModel):
    text: str
    force_status: Optional[Literal['pending','approved','auto','rejected']] = None

class ReviewAction(BaseModel):
    id: int

class ModeSet(BaseModel):
    mode: Literal['strict','auto']
    confidence_threshold: Optional[float] = None  # 0..1

########################################
# TF-IDF retriever (light, CPU-only)
########################################

_vectorizer_lock = threading.Lock()
_vectorizer: Optional[TfidfVectorizer] = None
_matrix = None
_corpus_ids: List[int] = []


def _load_vectorizer():
    global _vectorizer, _matrix, _corpus_ids
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            obj = pickle.load(f)
            _vectorizer = obj['vectorizer']
            _matrix = obj['matrix']
            _corpus_ids = obj['ids']
    else:
        _vectorizer = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))
        _matrix = None
        _corpus_ids = []


def _save_vectorizer():
    if _vectorizer is None:
        return
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'vectorizer': _vectorizer, 'matrix': _matrix, 'ids': _corpus_ids}, f)


def _rebuild_index():
    """Rebuild TF-IDF index from approved+auto memories."""
    global _vectorizer, _matrix, _corpus_ids
    with db() as conn:
        rows = conn.execute("SELECT id, content FROM memory WHERE status IN ('approved','auto') ORDER BY id").fetchall()
    texts = [r['content'] for r in rows]
    ids = [r['id'] for r in rows]
    if not texts:
        _matrix = None
        _corpus_ids = []
        return
    if _vectorizer is None:
        _load_vectorizer()
    _matrix = _vectorizer.fit_transform(texts)
    _corpus_ids = ids
    _save_vectorizer()


# Initialize
_load_vectorizer()
_rebuild_index()

########################################
# Heuristics (replace with your real models later)
########################################

def summarize(text: str, max_chars: int = 200) -> str:
    text = text.strip().replace('\n', ' ')
    if len(text) <= max_chars:
        return text
    # naive sentence cut
    cut = text[:max_chars]
    last_period = cut.rfind('.')
    if last_period > 40:
        return cut[:last_period+1]
    return cut + '…'


def estimate_confidence(text: str) -> float:
    """Heuristic: higher confidence if the statement looks factual/declarative and is longer but concise."""
    t = text.strip()
    score = 0.5
    if len(t) > 40:
        score += 0.15
    if 80 <= len(t) <= 300:
        score += 0.15
    # ends with period → declarative
    if t.endswith('.'):
        score += 0.1
    # contains numbers or dates
    if any(c.isdigit() for c in t):
        score += 0.05
    # cap range
    return max(0.0, min(1.0, score))


def get_setting(key: str, default: str) -> str:
    with db() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row['value'] if row else default


def set_setting(key: str, value: str):
    with db() as conn:
        conn.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
        conn.commit()

########################################
# API endpoints
########################################

@app.get("/health")
def health():
    return {"ok": True, "mode": get_setting('mode','strict'), "threshold": float(get_setting('confidence_threshold','0.9'))}


@app.post("/learn")
def learn(data: LearnIn):
    mode = get_setting('mode', 'strict')
    threshold = float(get_setting('confidence_threshold', '0.9'))

    sm = summarize(data.text)
    conf = estimate_confidence(data.text)

    status = 'pending'
    auto_reason = None

    if data.force_status:
        status = data.force_status
    else:
        if mode == 'auto' and conf >= threshold:
            status = 'auto'
            auto_reason = f"auto-saved: conf {conf:.2f} >= threshold {threshold:.2f}"
        else:
            status = 'pending'

    with db() as conn:
        cur = conn.execute(
            "INSERT INTO memory(content, summary, confidence, status, created_at) VALUES (?,?,?,?,?)",
            (data.text, sm, conf, status, datetime.utcnow().isoformat())
        )
        mem_id = cur.lastrowid
        conn.commit()

    if status in ('approved','auto'):
        _rebuild_index()

    return {
        "id": mem_id,
        "summary": sm,
        "confidence": conf,
        "status": status,
        "note": auto_reason
    }


@app.get("/review/pending")
def pending(limit: int = 50, offset: int = 0):
    with db() as conn:
        rows = conn.execute(
            "SELECT id, summary, confidence, created_at FROM memory WHERE status='pending' ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset)
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.post("/review/approve")
def approve(act: ReviewAction):
    with db() as conn:
        cur = conn.execute("UPDATE memory SET status='approved' WHERE id=? AND status='pending'", (act.id,))
        if cur.rowcount == 0:
            raise HTTPException(404, "id not found or not pending")
        conn.commit()
    _rebuild_index()
    return {"ok": True, "id": act.id}


@app.post("/review/reject")
def reject(act: ReviewAction):
    with db() as conn:
        cur = conn.execute("UPDATE memory SET status='rejected' WHERE id=? AND status='pending'", (act.id,))
        if cur.rowcount == 0:
            raise HTTPException(404, "id not found or not pending")
        conn.commit()
    return {"ok": True, "id": act.id}


@app.get("/memory")
def memory_list(q: Optional[str] = Query(default=None, description="optional search query"), top_k: int = 10):
    with db() as conn:
        if q:
            # simple TF-IDF search if index exists
            if _matrix is None or _vectorizer is None or not _corpus_ids:
                rows = conn.execute("SELECT id, summary, content, status, confidence, created_at FROM memory WHERE status IN ('approved','auto') ORDER BY id DESC LIMIT ?", (top_k,)).fetchall()
                return {"items": [dict(r) for r in rows], "note": "index empty, returned latest"}
            q_vec = _vectorizer.transform([q])
            sims = cosine_similarity(q_vec, _matrix).ravel()
            top_idx = sims.argsort()[::-1][:top_k]
            ids = [ _corpus_ids[i] for i in top_idx ]
            placeholders = ','.join('?' for _ in ids)
            rows = conn.execute(f"SELECT id, summary, content, status, confidence, created_at FROM memory WHERE id IN ({placeholders})", ids).fetchall()
            # keep order by similarity
            by_id = {r['id']: dict(r) for r in rows}
            ordered = [by_id[i] for i in ids if i in by_id]
            return {"items": ordered}
        else:
            rows = conn.execute("SELECT id, summary, content, status, confidence, created_at FROM memory ORDER BY id DESC LIMIT ?", (top_k,)).fetchall()
            return {"items": [dict(r) for r in rows]}


@app.delete("/memory/{mem_id}")
def memory_delete(mem_id: int):
    with db() as conn:
        conn.execute("DELETE FROM memory WHERE id=?", (mem_id,))
        conn.commit()
    _rebuild_index()
    return {"ok": True}


@app.get("/mode")
def get_mode():
    return {"mode": get_setting('mode','strict'), "confidence_threshold": float(get_setting('confidence_threshold','0.9'))}


@app.post("/mode")
def set_mode(cfg: ModeSet):
    set_setting('mode', cfg.mode)
    if cfg.confidence_threshold is not None:
        thr = max(0.0, min(1.0, float(cfg.confidence_threshold)))
        set_setting('confidence_threshold', str(thr))
    return {"ok": True, "mode": cfg.mode, "confidence_threshold": float(get_setting('confidence_threshold','0.9'))}


@app.post("/chat")
def chat(inp: ChatIn):
    """Minimal chat: retrieve relevant memories and produce a simple reply.
    Replace the reply generator with an LLM when available.
    """
    context_snippets: List[str] = []
    if _matrix is not None and _vectorizer is not None and _corpus_ids:
        q_vec = _vectorizer.transform([inp.message])
        sims = cosine_similarity(q_vec, _matrix).ravel()
        top_idx = sims.argsort()[::-1][:inp.top_k]
        ids = [ _corpus_ids[i] for i in top_idx ]
        with db() as conn:
            placeholders = ','.join('?' for _ in ids)
            rows = conn.execute(f"SELECT id, summary FROM memory WHERE id IN ({placeholders})", ids).fetchall()
            context_snippets = [f"[{r['id']}] {r['summary']}" for r in rows]

    # Naive reply (echo + refs). Swap with LLM for real use.
    reply = (
        "Bạn hỏi: " + inp.message + "\n\n"
        + ("Gợi ý từ trí nhớ:\n" + "\n".join(context_snippets) if context_snippets else "(Chưa có tri thức liên quan trong trí nhớ)")
    )
    return {"reply": reply, "context": context_snippets}


########################################
# How to run (for reference):
#   pip install fastapi uvicorn scikit-learn
#   uvicorn app:app --reload --port 8000
#
# Endpoints quick check:
#   GET  /health
#   POST /mode               {"mode":"strict"|"auto", "confidence_threshold":0.9}
#   POST /learn              {"text":"new knowledge"}
#   GET  /review/pending
#   POST /review/approve     {"id": 1}
#   POST /review/reject      {"id": 1}
#   GET  /memory?q=keyword
#   DELETE /memory/{id}
#   POST /chat               {"message":"hello"}
########################################
