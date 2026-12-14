"""Scenarios 8-10 + auth, manual correction, sessions, dashboard and page rendering."""
import io
from datetime import date, datetime, timedelta

import openpyxl
import pytest

from tests.conftest import Client, FakeCapture


@pytest.fixture()
def seeded(ext, make_user):
    ids = {}
    ids["ali"], _ = make_user("R001", "Ali Khan", "MCA", seed=51)
    ids["sara"], _ = make_user("R002", "Sara Ahmed", "BCA", seed=52)
    ids["raj"], _ = make_user("R003", "Raj Verma", "MCA", seed=53)
    today = date.today()
    ext.attendance.mark_attendance(ids["ali"], 0.9, when=datetime.combine(today, datetime.min.time()).replace(hour=9, minute=1))
    ext.attendance.mark_attendance(ids["sara"], 0.9, when=datetime.combine(today, datetime.min.time()).replace(hour=9, minute=5))
    y = today - timedelta(days=1)
    ext.attendance.mark_attendance(ids["ali"], 0.9, when=datetime.combine(y, datetime.min.time()).replace(hour=9, minute=2))
    return ids


# ---------------------------------------------------------------- 8. search / filter
def test_search_and_filters(ext, seeded):
    am = ext.attendance
    assert {r["full_name"] for r in am.query(search="ali")} == {"Ali Khan"}
    assert {r["unique_id"] for r in am.query(search="R002")} == {"R002"}
    assert len(am.query(department="MCA")) == 2
    today = date.today()
    assert len(am.query(date_from=today, date_to=today)) == 2
    assert len(am.query(user_id=seeded["ali"])) == 2
    assert am.query(search="%") == []                      # wildcard chars are escaped, not interpreted


def test_daily_and_monthly_views(ext, seeded):
    roster = ext.attendance.daily_roster(date.today())
    status = {r["full_name"]: r["status"] for r in roster}
    assert status == {"Ali Khan": "Present", "Raj Verma": "Absent", "Sara Ahmed": "Present"}
    today = date.today()
    monthly = {r["full_name"]: r for r in ext.attendance.monthly_summary(today.year, today.month)}
    assert monthly["Ali Khan"]["present"] >= 1 and monthly["Raj Verma"]["present"] == 0
    assert 0 <= monthly["Ali Khan"]["percentage"] <= 100


def test_attendance_page_filters(client, seeded):
    html = client.get("/attendance?report=records&q=sara&date_from=2000-01-01").get_data(as_text=True)
    assert 'fw-semibold">Sara Ahmed' in html and 'fw-semibold">Ali Khan' not in html   # table rows only
    html = client.get(f"/attendance?report=daily&date={date.today()}").get_data(as_text=True)
    assert "Raj Verma" in html and "Absent" in html
    assert client.get("/attendance?report=records&date_from=2026-05-01&date_to=2026-01-01").status_code == 200  # flashes error


def test_dashboard_numbers(ext, seeded):
    d = ext.attendance.dashboard()
    assert d["total_users"] == 3 and d["present_today"] == 2 and d["absent_today"] == 1
    assert d["percentage"] == pytest.approx(66.7, abs=0.1)
    assert len(d["chart_days"]) == 14 and d["recent"]


# ---------------------------------------------------------------- 9. exports
@pytest.mark.parametrize("report,params", [("records", "date_from=2000-01-01"), ("daily", ""),
                                           ("monthly", ""), ("user", "user_id={ali}")])
def test_exports_all_formats(client, seeded, report, params):
    q = f"report={report}&" + params.format(ali=seeded["ali"])
    r = client.get(f"/reports/export/csv?{q}")
    assert r.status_code == 200 and "Ali Khan" in r.get_data(as_text=True)
    r = client.get(f"/reports/export/xlsx?{q}")
    assert r.status_code == 200
    ws = openpyxl.load_workbook(io.BytesIO(r.data)).active
    cells = [str(c.value) for row in ws.iter_rows() for c in row if c.value is not None]
    assert any("Ali Khan" in c for c in cells) and any("Attendance" in c for c in cells)
    r = client.get(f"/reports/export/pdf?{q}")
    assert r.status_code == 200 and r.data.startswith(b"%PDF") and len(r.data) > 1500


def test_export_empty_and_bad_format(client):
    assert client.get("/reports/export/pdf?report=records").data.startswith(b"%PDF")
    assert client.get("/reports/export/docx").status_code == 404


# ---------------------------------------------------------------- 10. error handling
def test_camera_errors_are_reported(app):
    app2 = app
    ext = app2.extensions["fas"]
    ext.camera._factory = lambda idx: FakeCapture(opened=False)
    c = Client(app2); c.login()
    r = c.post("/api/camera/start")
    assert r.status_code == 503 and "Could not open camera" in r.get_json()["error"]
    r = c.post("/api/recognition/start")
    assert r.status_code == 503

    def boom(idx): raise OSError("device busy")
    ext.camera._factory = boom
    assert "device busy" in c.post("/api/camera/start").get_json()["error"]
    assert c.post("/api/register/capture").status_code == 409        # camera off


def test_engine_unavailable_is_reported(app):
    from recognition.face_recognizer import EngineUnavailable
    ext = app.extensions["fas"]
    def fail(): raise EngineUnavailable("facenet-pytorch is not installed")
    ext.engines.factory = fail
    c = Client(app); c.login()
    assert c.post("/api/camera/start").status_code == 200
    r = c.post("/api/recognition/start")
    assert r.status_code == 503 and "facenet" in r.get_json()["error"]


def test_database_error_does_not_crash_marking(ext, make_user):
    uid, _ = make_user("D1", "Db Test", "MCA", seed=61)
    original = ext.attendance.db.session
    def broken(): raise RuntimeError("disk I/O error")
    ext.attendance.db.session = broken
    try:
        res = ext.attendance.mark_attendance(uid)
    finally:
        ext.attendance.db.session = original
    assert res.status == "error" and "Database error" in res.message


# ---------------------------------------------------------------- security
def test_auth_and_csrf(app):
    c = Client(app)
    assert c.get("/").status_code == 302 and "/login" in c.get("/").headers["Location"]
    assert c.get("/api/dashboard").status_code == 401
    assert c.get("/video_feed").status_code == 302
    assert c.get("/users/1/photo").status_code == 302
    assert c.login(pw="wrong").status_code == 200                   # re-renders login
    assert c.login().status_code == 302
    r = c.c.post("/api/camera/stop")                                # no CSRF header
    assert r.status_code == 400
    assert c.get("/logout").status_code == 302 and c.get("/").status_code == 302


def test_login_lockout(app):
    c = Client(app)
    for _ in range(5):
        c.login(pw="nope")
    assert c.login().status_code == 429                              # even the right password is blocked


def test_embeddings_never_exposed(client, seeded):
    for url in ("/users", "/api/dashboard", "/attendance", "/reports", "/settings"):
        body = client.get(url).get_data(as_text=True).lower()
        assert "face_embedding" not in body and "embedding\":" not in body
    assert client.get("/api/users/1").status_code in (404, 405)


# ---------------------------------------------------------------- manual correction & sessions
def test_manual_correction(client, ext, seeded):
    today = date.today().isoformat()
    r = client.post("/api/attendance", {"user_id": seeded["raj"], "date": today, "time": "10:15", "status": "Late"})
    assert r.status_code == 200
    rid = r.get_json()["id"]
    assert client.post("/api/attendance", {"user_id": seeded["raj"], "date": today, "time": "10:20", "status": "Present"}).status_code == 422
    assert client.post("/api/attendance", {"user_id": seeded["raj"], "date": "31-12-2026", "time": "10:20", "status": "Present"}).status_code == 422
    assert client.put(f"/api/attendance/{rid}", {"status": "Excused", "time": "11:00"}).status_code == 200
    row = next(x for x in ext.attendance.query(user_id=seeded["raj"]) if x["id"] == rid)
    assert row["status"] == "Excused" and row["time"] == "11:00:00" and row["source"] == "manual"
    assert client.put(f"/api/attendance/{rid}", {"status": "Bogus"}).status_code == 422
    assert client.delete(f"/api/attendance/{rid}").status_code == 200
    assert client.delete(f"/api/attendance/{rid}").status_code == 404


def test_sessions(client, ext, seeded):
    am = ext.attendance
    assert am.active_session()["name"] == "General Session"
    sid = am.create_session("AI Lab", None, "10:00", "11:30")
    with pytest.raises(ValueError):
        am.create_session("AI Lab")                                   # duplicate name
    with pytest.raises(ValueError):
        am.create_session("Bad", None, "12:00", "11:00")              # end before start
    am.activate_session(sid)
    assert am.active_session()["name"] == "AI Lab"
    with pytest.raises(ValueError):
        am.delete_session(sid)                                        # active
    general = next(s for s in am.list_sessions() if s["name"] == "General Session")
    with pytest.raises(ValueError):
        am.delete_session(general["id"])                              # has records
    r = client.get("/settings")
    assert r.status_code == 200 and "AI Lab" in r.get_data(as_text=True)


def test_settings_validation(ext):
    with pytest.raises(ValueError):
        ext.settings.update({"recognition_threshold": 5})
    with pytest.raises(ValueError):
        ext.settings.update({"camera_index": "abc"})
    ext.settings.update({"recognition_threshold": "0.72", "liveness_enabled": False})
    assert ext.settings.snapshot().recognition_threshold == 0.72 and not ext.settings.snapshot().liveness_enabled


def test_change_password(app, client):
    r = client.c.post("/settings/password", data={"current_password": "admin123", "new_password": "NewPass#123",
                                                  "confirm_password": "NewPass#123", "csrf_token": client.token()})
    assert r.status_code == 302
    c2 = Client(app)
    assert c2.login(pw="admin123").status_code == 200
    assert c2.login(pw="NewPass#123").status_code == 302


def test_user_edit_delete_cascades(client, ext, seeded):
    assert client.put(f"/api/users/{seeded['sara']}", {"full_name": "Sara A. Ahmed", "department": "BCA", "email": ""}).status_code == 200
    assert client.put(f"/api/users/{seeded['sara']}", {"full_name": "1", "department": "BCA"}).status_code == 422
    assert client.delete(f"/api/users/{seeded['sara']}").status_code == 200
    assert not ext.attendance.query(search="Sara")                    # attendance removed with the user
    assert ext.embeddings.user_count == 2


# ---------------------------------------------------------------- every page renders
@pytest.mark.parametrize("url", ["/", "/register", "/recognition", "/attendance", "/attendance?report=monthly",
                                 "/attendance?report=user", "/reports", "/users", "/settings", "/nope"])
def test_pages_render(client, seeded, url):
    r = client.get(url)
    assert r.status_code in (200, 404)
    assert b"Traceback" not in r.data


def test_video_feed_streams_when_camera_on(client, ext):
    assert client.get("/video_feed").status_code == 409
    client.post("/api/camera/start")
    r = client.get("/video_feed", buffered=False)
    chunk = next(iter(r.response))
    assert r.mimetype == "multipart/x-mixed-replace" and b"image/jpeg" in chunk
    r.close()
