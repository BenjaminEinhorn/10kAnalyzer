"""Persistent FAISS cosine search, SQLite FTS5 BM25, and rank fusion."""

import logging
import re
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from threading import Lock
from time import monotonic

import numpy as np

LOGGER = logging.getLogger(__name__)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CANDIDATES = 24
RESULTS = 6
STOP_WORDS = frozenset(
    "a about an and are as at be by can did do does for from has have how i in is it me of on or "
    "s tell than that the their this to was were what when where which who why will with would".split()
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    digest TEXT UNIQUE NOT NULL,
    is_sample INTEGER NOT NULL,
    source_url TEXT,
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    page INTEGER,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_text USING fts5(
    content, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS index_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunk_text(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS index_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunk_text(chunk_text, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TABLE IF NOT EXISTS search_state (
    id INTEGER PRIMARY KEY CHECK(id = 1),
    revision INTEGER NOT NULL,
    model TEXT,
    faiss_index BLOB
);
INSERT OR IGNORE INTO search_state(id, revision) VALUES (1, 0);
"""


def keyword_terms(question):
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", question.lower())))
    return ([token for token in tokens if token not in STOP_WORDS] or tokens)[:40]


def fuse_rankings(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] += 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:RESULTS]


class SearchLibrary:
    def __init__(self, database_path, model_cache):
        self.path = database_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model_cache = model_cache
        self._model = None
        self._retry_at = 0
        self._semantic_lock = Lock()
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if not any(row["name"] == "source_url" for row in db.execute("PRAGMA table_info(documents)")):
                db.execute("ALTER TABLE documents ADD COLUMN source_url TEXT")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def documents(self):
        with self.connection() as db:
            return [
                dict(row)
                for row in db.execute("""
                    SELECT d.id, d.name, d.added_at, d.is_sample, d.source_url, count(c.id) AS passages
                    FROM documents d JOIN chunks c ON c.document_id = d.id
                    GROUP BY d.id ORDER BY d.added_at DESC, d.id DESC
                """)
            ]

    @staticmethod
    def invalidate_index(db):
        db.execute("UPDATE search_state SET revision=revision+1, faiss_index=NULL WHERE id=1")

    def document_id_for(self, digest):
        with self.connection() as db:
            row = db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone()
            return row["id"] if row else None

    def add(self, name, digest, chunks, is_sample=False, *, source_url=None):
        with self.connection() as db:
            row = db.execute(
                "INSERT INTO documents(name, digest, is_sample, source_url) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(digest) DO NOTHING RETURNING id",
                (name, digest, is_sample, source_url),
            ).fetchone()
            if row is None:
                existing = db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone()
                return existing["id"], False
            document_id = row["id"]
            db.executemany(
                "INSERT INTO chunks(document_id, position, page, content) VALUES (?, ?, ?, ?)",
                ((document_id, position, page, content)
                 for position, (page, content) in enumerate(chunks, 1)),
            )
            self.invalidate_index(db)
            return document_id, True

    def remove(self, document_id):
        with self.connection() as db:
            deleted = db.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount
            if deleted:
                self.invalidate_index(db)
            return bool(deleted)

    def _embedder(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                EMBEDDING_MODEL, cache_dir=str(self.model_cache), threads=2,
            )
        return self._model

    @staticmethod
    def _vectors(faiss, embeddings):
        vectors = np.ascontiguousarray(list(embeddings), dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors

    def _load_index(self, faiss, model):
        with self.connection() as db:
            db.execute("BEGIN")
            state = db.execute("SELECT * FROM search_state WHERE id=1").fetchone()
            if state["model"] == EMBEDDING_MODEL and state["faiss_index"] is not None:
                binary = np.frombuffer(state["faiss_index"], dtype=np.uint8)
                return state["revision"], faiss.deserialize_index(binary)
            rows = db.execute("SELECT content FROM chunks ORDER BY id").fetchall()
        if not rows:
            return state["revision"], None

        index = faiss.IndexFlatIP(model.embedding_size)
        # Add batches directly so ingestion does not retain all embedding arrays in memory.
        for offset in range(0, len(rows), 64):
            batch = [row["content"] for row in rows[offset:offset + 64]]
            index.add(self._vectors(faiss, model.passage_embed(batch, batch_size=16)))
        binary = faiss.serialize_index(index).tobytes()
        with self.connection() as db:
            db.execute(
                "UPDATE search_state SET model=?, faiss_index=? WHERE id=1 AND revision=?",
                (EMBEDDING_MODEL, binary, state["revision"]),
            )
        return state["revision"], index

    def _semantic_query(self, question):
        with self._semantic_lock:
            if monotonic() < self._retry_at:
                return None
            try:
                import faiss

                faiss.omp_set_num_threads(2)
                model = self._embedder()
                revision, index = self._load_index(faiss, model)
                if index is not None:
                    query = self._vectors(faiss, model.query_embed(question))
                    return faiss, revision, index, query
            except Exception:
                LOGGER.warning("Semantic search is unavailable", exc_info=True)
                self._retry_at = monotonic() + 60
        return None

    @staticmethod
    def _keyword_rank(db, question, document_id):
        terms = keyword_terms(question)
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        rows = db.execute("""
            SELECT c.id FROM chunk_text JOIN chunks c ON c.id = chunk_text.rowid
            WHERE chunk_text MATCH ? AND (? IS NULL OR c.document_id = ?)
            ORDER BY bm25(chunk_text), c.id LIMIT ?
        """, (match, document_id, document_id, CANDIDATES))
        return [row["id"] for row in rows]

    @staticmethod
    def _dense_rank(db, semantic, document_id):
        faiss, _, index, query = semantic
        rows = db.execute("SELECT id, document_id FROM chunks ORDER BY id").fetchall()
        positions = [i for i, row in enumerate(rows)
                     if document_id is None or row["document_id"] == document_id]
        if not positions:
            return []
        if document_id is not None:
            subset = faiss.IndexFlatIP(index.d)
            subset.add(index.reconstruct_batch(np.asarray(positions, dtype=np.int64)))
            index = subset
        _, indices = index.search(query, min(CANDIDATES, len(positions)))
        return [rows[positions[i]]["id"] for i in indices[0] if i >= 0]

    def search(self, question, document_id=None):
        with self.connection() as db:
            present = db.execute(
                "SELECT 1 FROM documents WHERE ? IS NULL OR id=? LIMIT 1",
                (document_id, document_id),
            ).fetchone()
        if not present:
            return [], "empty"

        semantic = self._semantic_query(question)
        with self.connection() as db:
            db.execute("BEGIN")
            revision = db.execute("SELECT revision FROM search_state WHERE id=1").fetchone()[0]
            keyword = self._keyword_rank(db, question, document_id)
            hybrid = semantic is not None and semantic[1] == revision
            dense = self._dense_rank(db, semantic, document_id) if hybrid else []
            ranked_ids = fuse_rankings(keyword, dense)
            results = []
            for chunk_id in ranked_ids:
                row = db.execute("""
                    SELECT c.position, c.page, c.content, d.id AS document_id, d.name, d.is_sample, d.source_url
                    FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id=?
                """, (chunk_id,)).fetchone()
                results.append(dict(row))
        return results, "hybrid" if hybrid else "keyword"
