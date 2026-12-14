"""SQLAlchemy ORM models."""
from __future__ import annotations

from datetime import date, datetime, time
from typing import List, Optional

from sqlalchemy import (Boolean, CheckConstraint, Date, DateTime, Float, ForeignKey,
                        Integer, LargeBinary, String, Time, UniqueConstraint)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

STATUSES = ("Present", "Late", "Excused")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    unique_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(100), index=True)
    department: Mapped[str] = mapped_column(String(60), index=True)
    email: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    # Encrypted (Fernet) float32 matrix of shape (n_samples, 512). Never exposed by any API.
    face_embedding: Mapped[bytes] = mapped_column(LargeBinary)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    consent_at: Mapped[datetime] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    attendance: Mapped[List["Attendance"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True)


class AttendanceSession(Base):
    """A class / working session (e.g. 'MCA Sem 3 - AI Lab')."""
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_name: Mapped[str] = mapped_column(String(100), unique=True)
    session_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)  # None = every day
    start_time: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    end_time: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)

    attendance: Mapped[List["Attendance"]] = relationship(back_populates="session")


class Attendance(Base):
    __tablename__ = "attendance"
    __table_args__ = (
        UniqueConstraint("user_id", "session_id", "attendance_date", name="uq_user_session_day"),
        CheckConstraint("status IN ('Present','Late','Excused')", name="ck_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    attendance_date: Mapped[date] = mapped_column(Date, index=True)
    attendance_time: Mapped[time] = mapped_column(Time)
    status: Mapped[str] = mapped_column(String(10), default="Present")
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), index=True)
    source: Mapped[str] = mapped_column(String(10), default="auto")      # auto | manual
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    user: Mapped["User"] = relationship(back_populates="attendance")
    session: Mapped["AttendanceSession"] = relationship(back_populates="attendance")


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(255))


class Admin(Base):
    __tablename__ = "admins"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
