"""Application configuration. Every value can be overridden with an environment variable."""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def load_config(overrides: dict | None = None) -> dict:
    cfg = {
        "DATA_DIR": Path(os.getenv("FAS_DATA_DIR", BASE_DIR / "data")),
        "EXPORT_DIR": Path(os.getenv("FAS_EXPORT_DIR", BASE_DIR / "exports")),
        "LOG_DIR": Path(os.getenv("FAS_LOG_DIR", BASE_DIR / "logs")),
        "DATABASE_URL": os.getenv("DATABASE_URL"),
        "SECRET_KEY": os.getenv("FAS_SECRET_KEY"),
        "ADMIN_USERNAME": os.getenv("ADMIN_USERNAME", "admin"),
        "ADMIN_PASSWORD": os.getenv("ADMIN_PASSWORD", "admin123"),
        "HOST": os.getenv("FAS_HOST", "127.0.0.1"),
        "PORT": int(os.getenv("FAS_PORT", "5000")),
        "DEVICE": os.getenv("FAS_DEVICE", "cpu"),          # "cpu" or "cuda"
        "TESTING": False,
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "PERMANENT_SESSION_LIFETIME": 60 * 60 * 8,          # 8 hours
        "MAX_CONTENT_LENGTH": 2 * 1024 * 1024,
        "LOGIN_MAX_FAILURES": 5,
        "LOGIN_LOCK_SECONDS": 300,
    }
    if overrides:
        cfg.update(overrides)
    for key in ("DATA_DIR", "EXPORT_DIR", "LOG_DIR"):
        cfg[key] = Path(cfg[key])
    cfg["FACES_DIR"] = cfg["DATA_DIR"] / "faces"
    for key in ("DATA_DIR", "EXPORT_DIR", "LOG_DIR", "FACES_DIR"):
        cfg[key].mkdir(parents=True, exist_ok=True)
    if not cfg["DATABASE_URL"]:
        cfg["DATABASE_URL"] = f"sqlite:///{(cfg['DATA_DIR'] / 'attendance.db').as_posix()}"
    if not cfg["SECRET_KEY"]:
        key_file = cfg["DATA_DIR"] / "flask_secret.key"
        if not key_file.exists():
            key_file.write_text(secrets.token_hex(32))
        cfg["SECRET_KEY"] = key_file.read_text().strip()
    return cfg
