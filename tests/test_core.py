"""Scenarios 1-7 from the spec: registration, recognition, unknown, multi-face, attendance, duplicates, timestamps."""
from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import func, select

from database.models import Attendance, User
from recognition.liveness import BlinkTracker
from tests.conftest import jitter, unit

BOX1, BOX2, BOX3 = (60, 60, 220, 260), (300, 80, 460, 280), (480, 100, 620, 280)


def frame():
    return np.zeros((480, 640, 3), np.uint8)


def run_steps(rec, n=6, start=100.0, dt=0.3):
    for i in range(n):
        rec.step(frame(), now=start + i * dt)


def count_att(ext):
    with ext.db.session() as s:
        return s.scalar(select(func.count(Attendance.id)))


# ---------------------------------------------------------------- 1. registration
def test_register_new_person(app, client, ext):
    base = unit(7)
    assert client.post("/api/camera/start").get_json()["ok"]
    for i in range(3):
        app.fake_engine.scene = [(BOX1, jitter(base, i))]
        r = client.post("/api/register/capture").get_json()
        assert r["ok"] and r["count"] == i + 1
    r = client.post("/api/register", {"unique_id": "MCA-001", "full_name": "Aman Mahra",
                                      "department": "MCA", "email": "a@b.com", "consent": True})
    assert r.status_code == 200 and r.get_json()["ok"]
    with ext.db.session() as s:
        u = s.scalar(select(User).where(User.unique_id == "MCA-001"))
        assert u and u.sample_count == 3 and u.consent_at
        blob = u.face_embedding
    assert base.tobytes() not in blob                       # stored encrypted, not raw
    assert ext.crypto.decrypt_array(blob).shape == (3, 512)
    assert ext.embeddings.user_count == 1


def test_registration_validation(app, client):
    client.post("/api/camera/start")
    app.fake_engine.scene = [(BOX1, unit(1))]
    for _ in range(3):
        client.post("/api/register/capture")
    ok = {"unique_id": "A1", "full_name": "Test User", "department": "MCA", "consent": True}
    assert client.post("/api/register", {**ok, "consent": False}).status_code == 422       # no consent
    assert client.post("/api/register", {**ok, "unique_id": "bad id!"}).status_code == 422  # bad ID
    assert client.post("/api/register", {**ok, "full_name": "X"}).status_code == 422
    assert client.post("/api/register", {**ok, "email": "nope"}).status_code == 422
    assert client.post("/api/register", ok).status_code == 200
    client.post("/api/register/reset")
    for _ in range(3):
        app.fake_engine.scene = [(BOX1, unit(99))]
        client.post("/api/register/capture")
    assert client.post("/api/register", ok).status_code == 409                              # duplicate ID


def test_capture_rejects_no_face_multiple_faces_and_duplicate_face(app, client, make_user):
    client.post("/api/camera/start")
    app.fake_engine.scene = []
    r = client.post("/api/register/capture")
    assert r.status_code == 422 and "No face" in r.get_json()["error"]
    app.fake_engine.scene = [(BOX1, unit(1)), (BOX2, unit(2))]
    assert "Multiple" in client.post("/api/register/capture").get_json()["error"]
    _, base = make_user("E1", "Existing Person", "MCA", seed=5)
    app.fake_engine.scene = [(BOX1, jitter(base, 777))]
    r = client.post("/api/register/capture")
    assert r.status_code == 409 and "already registered" in r.get_json()["error"]


def test_too_few_samples(app, client):
    client.post("/api/camera/start")
    app.fake_engine.scene = [(BOX1, unit(3))]
    client.post("/api/register/capture")
    r = client.post("/api/register", {"unique_id": "Z9", "full_name": "Zed Zed", "department": "MCA", "consent": True})
    assert r.status_code == 422


# ---------------------------------------------------------------- 2-5. recognition + attendance
@pytest.fixture()
def rec(ext):
    ext.settings.update({"liveness_enabled": False})
    ext.recognition.prepare()                    # no background thread: tests drive step() manually
    return ext.recognition


def test_recognise_registered_person_and_mark(app, ext, rec, make_user):
    uid, base = make_user("62053", "Aman Mahra", "MCA", seed=11)
    app.fake_engine.scene = [(BOX1, jitter(base, 5))]
    run_steps(rec)
    tracks = list(rec._tracks.values())
    assert len(tracks) == 1 and tracks[0].user["unique_id"] == "62053" and tracks[0].score > 0.9
    assert tracks[0].marked and tracks[0].status == "Attendance marked"
    assert count_att(ext) == 1
    ev = rec.events_since(0)
    assert ev[0]["type"] == "success" and ev[0]["name"] == "Aman Mahra"
    assert rec.draw(frame()).shape == (480, 640, 3)


def test_unknown_person_is_not_marked(app, ext, rec, make_user):
    make_user("62053", "Aman Mahra", "MCA", seed=11)
    app.fake_engine.scene = [(BOX1, unit(424242))]
    run_steps(rec)
    t = list(rec._tracks.values())[0]
    assert t.user is None and t.state == "unknown" and t.status == "Unknown"
    assert count_att(ext) == 0


def test_multiple_faces_known_and_unknown(app, ext, rec, make_user):
    _, a = make_user("A1", "Alice Kumar", "MCA", seed=21)
    _, b = make_user("B2", "Bob Singh", "BCA", seed=22)
    app.fake_engine.scene = [(BOX1, jitter(a, 1)), (BOX2, jitter(b, 2)), (BOX3, unit(31337))]
    run_steps(rec)
    names = {t.user["full_name"] if t.user else "Unknown" for t in rec._tracks.values()}
    assert names == {"Alice Kumar", "Bob Singh", "Unknown"}
    assert count_att(ext) == 2


def test_no_duplicate_attendance_same_day(app, ext, rec, make_user):
    uid, base = make_user("62053", "Aman Mahra", "MCA", seed=11)
    app.fake_engine.scene = [(BOX1, jitter(base, 5))]
    run_steps(rec)
    app.fake_engine.scene = []                           # person leaves ...
    run_steps(rec, n=8, start=200)
    app.fake_engine.scene = [(BOX1, jitter(base, 6))]    # ... and comes back (new track)
    run_steps(rec, start=300)
    assert count_att(ext) == 1
    assert ext.attendance.mark_attendance(uid).status == "duplicate"


def test_timestamps_and_late_status(ext, make_user):
    uid, _ = make_user("T1", "Time Test", "MCA", seed=33)
    sid = ext.attendance.create_session("Morning Lab", None, "09:00", "12:00")
    ext.attendance.activate_session(sid)
    r = ext.attendance.mark_attendance(uid, 0.9, when=datetime(2026, 3, 2, 9, 3, 7))
    assert r.status == "created" and r.record["time"] == "09:03:07" and r.record["date"] == "2026-03-02"
    assert r.record["status"] == "Present"
    uid2, _ = make_user("T2", "Late Person", "MCA", seed=34)
    assert ext.attendance.mark_attendance(uid2, when=datetime(2026, 3, 2, 9, 40, 0)).record["status"] == "Late"
    uid3, _ = make_user("T3", "Too Late", "MCA", seed=35)
    assert ext.attendance.mark_attendance(uid3, when=datetime(2026, 3, 2, 12, 30, 0)).status == "closed"


def test_ambiguous_lookalikes_are_rejected(ext, make_user):
    _, base = make_user("L1", "Twin One", "MCA", seed=41)
    make_user("L2", "Twin Two", "MCA", seed=41)          # practically identical embeddings
    m = ext.embeddings.match(base, threshold=0.6, margin=0.05)
    assert m.user is None and m.ambiguous


def test_liveness_requires_blink(app, ext, make_user):
    class Eyes:
        visible = True
        def eyes_visible(self, frame, box): return self.visible
    eyes = Eyes()
    ext.settings.update({"liveness_enabled": True})
    rec = ext.recognition
    rec._eyes = eyes
    rec.prepare()
    _, base = make_user("62053", "Aman Mahra", "MCA", seed=11)
    app.fake_engine.scene = [(BOX1, jitter(base, 5))]
    run_steps(rec, n=8)                                   # photo-like: eyes always "open", never blinks
    t = list(rec._tracks.values())[0]
    assert t.user and not t.live and count_att(ext) == 0 and t.status == "Blink to verify"
    for i, vis in enumerate([False] * 3 + [True] * 2):    # now the person blinks
        eyes.visible = vis
        rec.step(frame(), now=110 + i * 0.01)
    assert count_att(ext) == 1


def test_blink_state_machine():
    def feed(seq):
        b = BlinkTracker()
        return any(b.update(bool(x)) for x in seq)
    assert feed([1] * 5 + [0] * 3 + [1] * 2)
    assert not feed([1] * 10)                    # static photo
    assert not feed([1] * 5 + [0] + [1] * 4)     # 1-frame detector flicker
    assert not feed([1] * 5 + [0] * 30 + [1] * 5)  # looked away
