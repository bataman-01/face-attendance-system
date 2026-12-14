"""In-memory index of all registered face embeddings with cosine-similarity matching."""
import logging
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sqlalchemy import select

from database.models import User

log = logging.getLogger(__name__)


@dataclass
class MatchResult:
    user: Optional[Dict]        # {id, unique_id, full_name, department} or None for "Unknown"
    score: float                # best cosine similarity found (even when rejected)
    ambiguous: bool = False     # True if the best user was rejected for being too close to #2


class EmbeddingManager:
    def __init__(self, db, crypto):
        self.db, self.crypto = db, crypto
        self._lock = threading.Lock()
        self._matrix = np.zeros((0, 512), dtype=np.float32)
        self._owner = np.zeros(0, dtype=np.int64)       # row -> index in self._users
        self._users: List[Dict] = []

    def refresh(self) -> int:
        """(Re)load and decrypt every user's embeddings. Call after register / delete."""
        rows, owners, users = [], [], []
        with self.db.session() as s:
            for u in s.scalars(select(User)):
                try:
                    emb = self.crypto.decrypt_array(u.face_embedding)
                except Exception as exc:
                    log.error("Skipping user %s: %s", u.unique_id, exc)
                    continue
                emb = emb.astype(np.float32)
                emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
                users.append({"id": u.id, "unique_id": u.unique_id,
                              "full_name": u.full_name, "department": u.department})
                rows.append(emb)
                owners.extend([len(users) - 1] * len(emb))
        with self._lock:
            self._matrix = np.vstack(rows) if rows else np.zeros((0, 512), dtype=np.float32)
            self._owner = np.asarray(owners, dtype=np.int64)
            self._users = users
        log.info("Embedding index: %d users, %d samples", len(users), len(self._owner))
        return len(users)

    @property
    def user_count(self) -> int:
        return len(self._users)

    def match(self, emb: np.ndarray, threshold: float, margin: float = 0.0) -> MatchResult:
        with self._lock:
            matrix, owner, users = self._matrix, self._owner, self._users
        if len(users) == 0:
            return MatchResult(None, 0.0)
        q = np.asarray(emb, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-10)
        sims = matrix @ q                                  # cosine similarity (unit vectors)
        per_user = np.full(len(users), -1.0, dtype=np.float32)
        np.maximum.at(per_user, owner, sims)
        order = np.argsort(per_user)[::-1]
        best = float(per_user[order[0]])
        second = float(per_user[order[1]]) if len(order) > 1 else -1.0
        if best < threshold:
            return MatchResult(None, best)
        if len(order) > 1 and (best - second) < margin:
            return MatchResult(None, best, ambiguous=True)
        return MatchResult(dict(users[order[0]]), best)
