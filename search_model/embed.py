"""Text embeddings (Gemini API). To use another model, change only this module and rebuild the index (P5).

Vectors are cached in SQLite by (model, size, task type, text hash): a text is never sent twice and an
interrupted run continues where it stopped.
"""
from __future__ import annotations

import hashlib
import random
import sqlite3
import time

import numpy as np

from search_model.config import secret

DOCUMENT, QUERY = "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"
RETRY_STATUS = {429, 500, 502, 503, 504}


def _request(client, texts: list[str], task: str, e: dict) -> np.ndarray:
    """One API call with exponential backoff on temporary errors; returns unit-length vectors."""
    import httpx
    from google.genai import errors, types
    config = types.EmbedContentConfig(task_type=task, output_dimensionality=e["output_dim"])
    for attempt in range(e["max_retries"] + 1):
        time.sleep(e["min_interval_s"])
        try:
            resp = client.models.embed_content(model=e["model"], contents=texts, config=config)
            break
        except (errors.APIError, httpx.TransportError) as exc:
            temporary = not isinstance(exc, errors.APIError) or exc.code in RETRY_STATUS
            if not temporary or attempt == e["max_retries"]:
                raise
            time.sleep(min(e["backoff_base_s"] * 2 ** attempt, e["backoff_max_s"]) * random.uniform(0.8, 1.2))
    vecs = np.asarray([x.values for x in resp.embeddings], dtype=np.float32)
    if vecs.shape != (len(texts), e["output_dim"]):
        raise RuntimeError(f"unexpected embedding shape {vecs.shape}")
    return vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)


def embed(texts: list[str], task: str, cfg: dict, progress: bool = False) -> np.ndarray:
    """(n, output_dim) float32 array of unit-length vectors, in the order of `texts`."""
    e = cfg["embedding"]
    keys = [f"{e['model']}|{e['output_dim']}|{task}|{hashlib.sha256(t.encode('utf-8')).hexdigest()}" for t in texts]
    path = cfg["paths"]["embedding_cache"]
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        have: dict[str, bytes] = {}
        unique = dict(zip(keys, texts))
        names = list(unique)
        for i in range(0, len(names), 500):          # stay under SQLite's parameter limit
            part = names[i:i + 500]
            have.update(con.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part))
        missing = [k for k in names if k not in have]
        if missing:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=secret(e["api_key_env"]),
                                  http_options=types.HttpOptions(timeout=int(e["timeout_s"] * 1000)))
            starts = range(0, len(missing), e["batch_size"])
            if progress:
                from tqdm import tqdm
                starts = tqdm(starts, desc="embedding", unit="batch")
            for i in starts:
                part = missing[i:i + e["batch_size"]]
                rows = [(k, v.tobytes()) for k, v in zip(part, _request(client, [unique[k] for k in part], task, e))]
                con.executemany("INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)", rows)
                con.commit()                          # an interruption loses at most one batch
                have.update(rows)
    finally:
        con.close()
    if not texts:
        return np.zeros((0, e["output_dim"]), np.float32)
    return np.stack([np.frombuffer(have[k], dtype=np.float32) for k in keys])
