"""All attendance business logic: marking, corrections, queries, summaries, report data."""
import logging
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from database.models import STATUSES, Attendance, AttendanceSession, User
from services import validators as v

log = logging.getLogger(__name__)

RECORD_COLUMNS = [("date", "Date"), ("time", "Time"), ("unique_id", "ID"), ("full_name", "Name"),
                  ("department", "Department"), ("session", "Session"), ("status", "Status")]
ROSTER_COLUMNS = [("unique_id", "ID"), ("full_name", "Name"), ("department", "Department"),
                  ("status", "Status"), ("time", "Time"), ("session", "Session")]
MONTHLY_COLUMNS = [("unique_id", "ID"), ("full_name", "Name"), ("department", "Department"),
                   ("present", "Present"), ("late", "Late"), ("excused", "Excused"),
                   ("working_days", "Working days"), ("percentage", "Attendance %")]


@dataclass
class MarkResult:
    status: str                      # created | duplicate | closed | no_session | error
    message: str = ""
    record: Optional[dict] = None


@dataclass
class ReportData:
    report: str
    title: str
    columns: List[tuple]
    rows: List[dict]
    meta: Dict[str, str] = field(default_factory=dict)


def _rec_to_dict(a: Attendance, u: User, s: AttendanceSession) -> dict:
    return {"id": a.id, "user_pk": u.id, "unique_id": u.unique_id, "full_name": u.full_name,
            "department": u.department, "date": a.attendance_date.isoformat(),
            "time": a.attendance_time.strftime("%H:%M:%S"), "status": a.status,
            "session": s.session_name, "session_id": s.id, "source": a.source,
            "confidence": a.confidence}


class AttendanceManager:
    def __init__(self, db, settings):
        self.db, self.settings = db, settings

    # ------------------------------------------------------------------ sessions
    def ensure_default_session(self):
        with self.db.session() as s:
            if s.scalar(select(func.count(AttendanceSession.id))) == 0:
                s.add(AttendanceSession(session_name="General Session", is_active=True))

    def list_sessions(self) -> List[dict]:
        with self.db.session() as s:
            return [{"id": x.id, "name": x.session_name, "date": x.session_date.isoformat() if x.session_date else "",
                     "start": x.start_time.strftime("%H:%M") if x.start_time else "",
                     "end": x.end_time.strftime("%H:%M") if x.end_time else "", "active": x.is_active}
                    for x in s.scalars(select(AttendanceSession).order_by(AttendanceSession.id))]

    def active_session(self) -> Optional[dict]:
        return next((x for x in self.list_sessions() if x["active"]), None)

    def create_session(self, name, session_date=None, start=None, end=None) -> int:
        name = (name or "").strip()
        if not 2 <= len(name) <= 100:
            raise ValueError("Session name must be 2-100 characters")
        sd = v.parse_date(session_date, "session date") if session_date else None
        st = v.parse_time(start, "start time") if start else None
        et = v.parse_time(end, "end time") if end else None
        if st and et and et <= st:
            raise ValueError("End time must be after start time")
        try:
            with self.db.session() as s:
                obj = AttendanceSession(session_name=name, session_date=sd, start_time=st, end_time=et)
                s.add(obj)
                s.flush()
                return obj.id
        except IntegrityError:
            raise ValueError("A session with this name already exists")

    def activate_session(self, session_id: int):
        with self.db.session() as s:
            target = s.get(AttendanceSession, session_id)
            if not target:
                raise ValueError("Session not found")
            for x in s.scalars(select(AttendanceSession)):
                x.is_active = (x.id == session_id)

    def delete_session(self, session_id: int):
        with self.db.session() as s:
            obj = s.get(AttendanceSession, session_id)
            if not obj:
                raise ValueError("Session not found")
            if obj.is_active:
                raise ValueError("Cannot delete the active session - activate another one first")
            if s.scalar(select(func.count(Attendance.id)).where(Attendance.session_id == session_id)):
                raise ValueError("This session has attendance records and cannot be deleted")
            s.delete(obj)

    # ------------------------------------------------------------------ marking
    def mark_attendance(self, user_id: int, confidence: float | None = None,
                        when: datetime | None = None) -> MarkResult:
        """Automatic marking (called by the recognition loop). Idempotent per user/session/day."""
        now = when or datetime.now()
        try:
            with self.db.session() as s:
                sess = s.scalar(select(AttendanceSession).where(AttendanceSession.is_active.is_(True)))
                if not sess:
                    return MarkResult("no_session", "No active attendance session")
                if sess.session_date and sess.session_date != now.date():
                    return MarkResult("closed", f"Session is scheduled for {sess.session_date}")
                if sess.end_time and now.time() > sess.end_time:
                    return MarkResult("closed", f"Session closed at {sess.end_time:%H:%M}")
                user = s.get(User, user_id)
                if not user:
                    return MarkResult("error", "User no longer exists")

                existing = s.scalar(select(Attendance).where(
                    Attendance.user_id == user_id, Attendance.session_id == sess.id,
                    Attendance.attendance_date == now.date()))
                if existing:
                    return MarkResult("duplicate", "Already marked today", _rec_to_dict(existing, user, sess))

                status = "Present"
                if sess.start_time:
                    cutoff = datetime.combine(now.date(), sess.start_time) + timedelta(
                        minutes=self.settings.snapshot().late_grace_minutes)
                    if now > cutoff:
                        status = "Late"
                rec = Attendance(user_id=user_id, attendance_date=now.date(),
                                 attendance_time=now.time().replace(microsecond=0), status=status,
                                 session_id=sess.id, source="auto",
                                 confidence=round(confidence, 4) if confidence is not None else None)
                try:
                    s.add(rec)
                    s.flush()
                except IntegrityError:                         # concurrent insert won the race
                    s.rollback()
                    return MarkResult("duplicate", "Already marked today")
                return MarkResult("created", f"{status} - {now:%H:%M:%S}", _rec_to_dict(rec, user, sess))
        except Exception as exc:
            log.exception("mark_attendance failed")
            return MarkResult("error", f"Database error: {exc}")

    # ------------------------------------------------------------------ manual correction
    def add_manual(self, user_id: int, att_date, att_time, status: str, session_id: int | None = None) -> int:
        d, t = v.parse_date(att_date), v.parse_time(att_time)
        if status not in STATUSES:
            raise ValueError("Invalid status")
        with self.db.session() as s:
            if not s.get(User, user_id):
                raise ValueError("User not found")
            sess_id = session_id
            if sess_id is None:
                act = s.scalar(select(AttendanceSession).where(AttendanceSession.is_active.is_(True)))
                if not act:
                    raise ValueError("No active session")
                sess_id = act.id
            elif not s.get(AttendanceSession, sess_id):
                raise ValueError("Session not found")
            rec = Attendance(user_id=user_id, attendance_date=d, attendance_time=t, status=status,
                             session_id=sess_id, source="manual")
            try:
                s.add(rec)
                s.flush()
            except IntegrityError:
                s.rollback()
                raise ValueError("This user already has an attendance record for that session and date")
            return rec.id

    def update_record(self, record_id: int, status=None, att_date=None, att_time=None):
        with self.db.session() as s:
            rec = s.get(Attendance, record_id)
            if not rec:
                raise ValueError("Record not found")
            if status is not None:
                if status not in STATUSES:
                    raise ValueError("Invalid status")
                rec.status = status
            if att_date:
                rec.attendance_date = v.parse_date(att_date)
            if att_time:
                rec.attendance_time = v.parse_time(att_time)
            rec.source = "manual"
            try:
                s.flush()
            except IntegrityError:
                raise ValueError("Another record already exists for that user, session and date")

    def delete_record(self, record_id: int):
        with self.db.session() as s:
            rec = s.get(Attendance, record_id)
            if not rec:
                raise ValueError("Record not found")
            s.delete(rec)

    # ------------------------------------------------------------------ queries
    def departments(self) -> List[str]:
        with self.db.session() as s:
            return [d for d in s.scalars(select(User.department).distinct().order_by(User.department))]

    def query(self, search: str = "", date_from=None, date_to=None, department: str = "",
              session_id: int | None = None, status: str = "", user_id: int | None = None,
              limit: int | None = None) -> List[dict]:
        stmt = (select(Attendance, User, AttendanceSession)
                .join(User, Attendance.user_id == User.id)
                .join(AttendanceSession, Attendance.session_id == AttendanceSession.id))
        if search:
            stmt = stmt.where(User.full_name.contains(search, autoescape=True)
                              | User.unique_id.contains(search, autoescape=True))
        if date_from:
            stmt = stmt.where(Attendance.attendance_date >= date_from)
        if date_to:
            stmt = stmt.where(Attendance.attendance_date <= date_to)
        if department:
            stmt = stmt.where(User.department == department)
        if session_id:
            stmt = stmt.where(Attendance.session_id == session_id)
        if status:
            stmt = stmt.where(Attendance.status == status)
        if user_id:
            stmt = stmt.where(Attendance.user_id == user_id)
        stmt = stmt.order_by(Attendance.attendance_date.desc(), Attendance.attendance_time.desc())
        if limit:
            stmt = stmt.limit(limit)
        with self.db.session() as s:
            return [_rec_to_dict(a, u, ss) for a, u, ss in s.execute(stmt).all()]

    def daily_roster(self, day: date, department: str = "", session_id: int | None = None,
                     search: str = "") -> List[dict]:
        """Every registered user for a day: their status, or 'Absent'."""
        with self.db.session() as s:
            ustmt = select(User).order_by(User.full_name)
            if department:
                ustmt = ustmt.where(User.department == department)
            if search:
                ustmt = ustmt.where(User.full_name.contains(search, autoescape=True)
                                    | User.unique_id.contains(search, autoescape=True))
            astmt = (select(Attendance, AttendanceSession)
                     .join(AttendanceSession, Attendance.session_id == AttendanceSession.id)
                     .where(Attendance.attendance_date == day))
            if session_id:
                astmt = astmt.where(Attendance.session_id == session_id)
            by_user = {}
            for a, ss in s.execute(astmt).all():
                by_user.setdefault(a.user_id, (a, ss))
            rows = []
            for u in s.scalars(ustmt):
                a, ss = by_user.get(u.id, (None, None))
                rows.append({"user_pk": u.id, "unique_id": u.unique_id, "full_name": u.full_name,
                             "department": u.department, "date": day.isoformat(),
                             "status": a.status if a else "Absent",
                             "time": a.attendance_time.strftime("%H:%M:%S") if a else "-",
                             "session": ss.session_name if ss else "-",
                             "record_id": a.id if a else None})
            return rows

    def monthly_summary(self, year: int, month: int, department: str = "",
                        session_id: int | None = None, search: str = "") -> List[dict]:
        first, last = date(year, month, 1), date(year, month, monthrange(year, month)[1])
        with self.db.session() as s:
            wd_stmt = select(func.count(func.distinct(Attendance.attendance_date))).where(
                Attendance.attendance_date.between(first, last))
            if session_id:
                wd_stmt = wd_stmt.where(Attendance.session_id == session_id)
            working_days = s.scalar(wd_stmt) or 0

            ustmt = select(User).order_by(User.full_name)
            if department:
                ustmt = ustmt.where(User.department == department)
            if search:
                ustmt = ustmt.where(User.full_name.contains(search, autoescape=True)
                                    | User.unique_id.contains(search, autoescape=True))
            cstmt = (select(Attendance.user_id, Attendance.status, func.count(Attendance.id))
                     .where(Attendance.attendance_date.between(first, last))
                     .group_by(Attendance.user_id, Attendance.status))
            if session_id:
                cstmt = cstmt.where(Attendance.session_id == session_id)
            counts: Dict[int, Dict[str, int]] = {}
            for uid, st, n in s.execute(cstmt).all():
                counts.setdefault(uid, {})[st] = n

            rows = []
            for u in s.scalars(ustmt):
                c = counts.get(u.id, {})
                pres, late, exc = c.get("Present", 0), c.get("Late", 0), c.get("Excused", 0)
                pct = round((pres + late) * 100.0 / working_days, 1) if working_days else 0.0
                rows.append({"user_pk": u.id, "unique_id": u.unique_id, "full_name": u.full_name,
                             "department": u.department, "present": pres, "late": late,
                             "excused": exc, "working_days": working_days, "percentage": pct})
            return rows

    # ------------------------------------------------------------------ dashboard
    def dashboard(self) -> dict:
        today = date.today()
        active = self.active_session()
        with self.db.session() as s:
            total = s.scalar(select(func.count(User.id))) or 0
            pstmt = select(func.count(func.distinct(Attendance.user_id))).where(
                Attendance.attendance_date == today)
            if active:
                pstmt = pstmt.where(Attendance.session_id == active["id"])
            present = s.scalar(pstmt) or 0

            days = [today - timedelta(days=i) for i in range(13, -1, -1)]
            daily = dict(s.execute(
                select(Attendance.attendance_date, func.count(func.distinct(Attendance.user_id)))
                .where(Attendance.attendance_date >= days[0]).group_by(Attendance.attendance_date)).all())

            totals = dict(s.execute(select(User.department, func.count(User.id)).group_by(User.department)).all())
            pres_dept_stmt = (select(User.department, func.count(func.distinct(Attendance.user_id)))
                              .join(User, Attendance.user_id == User.id)
                              .where(Attendance.attendance_date == today).group_by(User.department))
            if active:
                pres_dept_stmt = pres_dept_stmt.where(Attendance.session_id == active["id"])
            pres_dept = dict(s.execute(pres_dept_stmt).all())

        return {
            "total_users": total, "present_today": present, "absent_today": max(total - present, 0),
            "percentage": round(present * 100.0 / total, 1) if total else 0.0,
            "active_session": active["name"] if active else None,
            "chart_days": [{"date": d.strftime("%d %b"), "count": daily.get(d, 0)} for d in days],
            "chart_depts": [{"department": d, "total": n, "present": pres_dept.get(d, 0)}
                            for d, n in sorted(totals.items())],
            "recent": self.query(limit=8),
        }

    # ------------------------------------------------------------------ report data (page + exports)
    def report_data(self, p: dict) -> ReportData:
        """Build the table for the attendance page *and* the CSV/XLSX/PDF exports."""
        kind = (p.get("report") or "records").lower()
        search = (p.get("q") or "").strip()
        dept = (p.get("department") or "").strip()
        sid = int(p["session_id"]) if str(p.get("session_id") or "").isdigit() else None
        status = (p.get("status") or "").strip()
        today = date.today()
        sess_name = next((x["name"] for x in self.list_sessions() if x["id"] == sid), "All sessions")
        meta = {"Department": dept or "All", "Session": sess_name}

        if kind == "daily":
            day = v.parse_date(p.get("date") or today.isoformat())
            rows = self.daily_roster(day, dept, sid, search)
            if status:
                rows = [r for r in rows if r["status"] == status]
            present = sum(r["status"] in ("Present", "Late") for r in rows)
            meta.update({"Date": day.isoformat(), "Present": f"{present} of {len(rows)}"})
            return ReportData("daily", f"Daily Attendance - {day:%d %b %Y}", ROSTER_COLUMNS, rows, meta)

        if kind == "monthly":
            y, m = v.parse_month(p.get("month") or today.strftime("%Y-%m"))
            rows = self.monthly_summary(y, m, dept, sid, search)
            meta.update({"Month": f"{date(y, m, 1):%B %Y}",
                         "Working days": str(rows[0]["working_days"] if rows else 0)})
            return ReportData("monthly", f"Monthly Attendance - {date(y, m, 1):%B %Y}", MONTHLY_COLUMNS, rows, meta)

        if kind == "user":
            uid = int(p["user_id"]) if str(p.get("user_id") or "").isdigit() else None
            if not uid:
                raise ValueError("Select a user")
            with self.db.session() as s:
                u = s.get(User, uid)
                if not u:
                    raise ValueError("User not found")
                name, code, udept = u.full_name, u.unique_id, u.department
            rows = self.query(user_id=uid, status=status, session_id=sid)
            counted = sum(r["status"] in ("Present", "Late") for r in rows)
            meta.update({"Name": name, "ID": code, "Department": udept, "Days attended": str(counted)})
            return ReportData("user", f"Attendance History - {name} ({code})", RECORD_COLUMNS, rows, meta)

        # default: filtered records
        d_from = v.parse_date(p["date_from"], "from date") if p.get("date_from") else today.replace(day=1)
        d_to = v.parse_date(p["date_to"], "to date") if p.get("date_to") else today
        if d_from > d_to:
            raise ValueError("'From' date must not be after 'To' date")
        rows = self.query(search, d_from, d_to, dept, sid, status)
        meta.update({"From": d_from.isoformat(), "To": d_to.isoformat(), "Records": str(len(rows))})
        if search:
            meta["Search"] = search
        return ReportData("records", "Attendance Records", RECORD_COLUMNS, rows, meta)
