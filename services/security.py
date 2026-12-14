"""Authentication helpers, CSRF protection and encryption of face data."""
import hmac
import io
import logging
import secrets
from functools import wraps
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

log = logging.getLogger(__name__)


# --- passwords -----------------------------------------------------------------
def hash_password(pw: str) -> str:
    return generate_password_hash(pw)


def verify_password(pw: str, hashed: str) -> bool:
    return check_password_hash(hashed, pw)


# --- login ---------------------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not session.get("admin_id"):
            if request.path.startswith("/api/"):
                return jsonify(ok=False, error="Authentication required"), 401
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapper


# --- CSRF ----------------------------------------------------------------------
def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def csrf_valid() -> bool:
    sent = request.headers.get("X-CSRFToken") or request.form.get("csrf_token", "")
    expected = session.get("csrf", "")
    return bool(expected) and hmac.compare_digest(sent, expected)


# --- encryption of embeddings at rest -----------------------------------------------
class FaceCrypto:
    """Fernet (AES-128-CBC + HMAC) encryption for face embeddings stored in the DB."""

    def __init__(self, key_file: Path):
        key_file = Path(key_file)
        if not key_file.exists():
            key_file.write_bytes(Fernet.generate_key())
            try:
                key_file.chmod(0o600)
            except OSError:
                pass
        self._fernet = Fernet(key_file.read_bytes())

    def encrypt_array(self, arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.save(buf, np.asarray(arr, dtype=np.float32), allow_pickle=False)
        return self._fernet.encrypt(buf.getvalue())

    def decrypt_array(self, blob: bytes) -> np.ndarray:
        try:
            raw = self._fernet.decrypt(blob)
        except InvalidToken as exc:
            raise ValueError("Cannot decrypt face data (wrong key file?)") from exc
        return np.load(io.BytesIO(raw), allow_pickle=False)
