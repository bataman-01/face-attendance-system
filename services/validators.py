"""Input validation helpers. Each raises ValueError with a user-friendly message."""
import re
from datetime import date, datetime, time

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{1,31}$")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,99}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def unique_id(v: str) -> str:
    v = (v or "").strip()
    if not _ID_RE.match(v):
        raise ValueError("ID must be 2-32 characters: letters, digits, . _ - /")
    return v


def full_name(v: str) -> str:
    v = re.sub(r"\s+", " ", (v or "").strip())
    if not _NAME_RE.match(v):
        raise ValueError("Name must be 2-100 characters and contain only letters, spaces, . ' -")
    return v


def department(v: str) -> str:
    v = re.sub(r"\s+", " ", (v or "").strip())
    if not 1 < len(v) <= 60:
        raise ValueError("Department / class is required (max 60 characters)")
    return v


def email(v) -> str | None:
    v = (v or "").strip()
    if not v:
        return None
    if len(v) > 120 or not _EMAIL_RE.match(v):
        raise ValueError("Invalid email address")
    return v


def password(v: str) -> str:
    if not v or len(v) < 8:
        raise ValueError("Password must be at least 8 characters")
    return v


def parse_date(v, field="date") -> date:
    try:
        return datetime.strptime(str(v).strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"Invalid {field} (expected YYYY-MM-DD)")


def parse_time(v, field="time") -> time:
    s = str(v).strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(s, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"Invalid {field} (expected HH:MM)")


def parse_month(v) -> tuple[int, int]:
    try:
        d = datetime.strptime(str(v).strip(), "%Y-%m")
        return d.year, d.month
    except ValueError:
        raise ValueError("Invalid month (expected YYYY-MM)")
