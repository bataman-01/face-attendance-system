"""Flask application - routes, wiring and security. Run with:  python app.py"""
import base64
import logging
import secrets
import threading
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from types import SimpleNamespace

import cv2
import numpy as np
from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

import config as app_config
from attendance.attendance_manager import AttendanceManager
from attendance.report_generator import ReportGenerator
from database.db import Database
from database.models import Admin, User
from recognition.camera import CameraError, CameraService
from recognition.embedding_manager import EmbeddingManager
from recognition.face_recognizer import EngineUnavailable, build_default_engine, crop_face
from recognition.live_service import RecognitionService
from services import validators as v
from services.security import (FaceCrypto, csrf_token, csrf_valid, hash_password,
                               login_required, verify_password)
from services.settings_service import SPEC, SettingsService

log = logging.getLogger("fas")
DEFAULT_PW_HINT = "admin123"


class EngineHolder:
    """Loads the (heavy) face models lazily, once, and remembers failures."""

    def __init__(self, factory):
        self.factory, self._engine, self._lock = factory, None, threading.Lock()

    def get(self):
        with self._lock:
            if self._engine is None:
                self._engine = self.factory()
            return self._engine


def setup_logging(cfg):
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        fh = RotatingFileHandler(cfg["LOG_DIR"] / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    if not any(type(h) is logging.StreamHandler for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def create_app(overrides: dict | None = None, engine_factory=None, camera_factory=None):
    cfg = app_config.load_config(overrides)
    setup_logging(cfg)
    app = Flask(__name__)
    app.config.update(cfg)

    # ------------------------------------------------------------ wiring
    db = Database(cfg["DATABASE_URL"])
    db.init_schema()
    settings = SettingsService(db)
    attendance = AttendanceManager(db, settings)
    attendance.ensure_default_session()
    crypto = FaceCrypto(cfg["DATA_DIR"] / "face_data.key")
    embeddings = EmbeddingManager(db, crypto)
    embeddings.refresh()
    camera = CameraService(capture_factory=camera_factory)
    engines = EngineHolder(engine_factory or (lambda: build_default_engine(cfg["DEVICE"])))
    recognition = RecognitionService(camera, engines.get, embeddings, attendance, settings)
    reports = ReportGenerator(cfg["EXPORT_DIR"])
    reg_buffers: dict = {}
    reg_lock = threading.Lock()
    login_failures: dict = {}

    with db.session() as s:
        if not s.scalar(select(func.count(Admin.id))):
            s.add(Admin(username=cfg["ADMIN_USERNAME"], password_hash=hash_password(cfg["ADMIN_PASSWORD"])))
            log.warning("Created default admin '%s' - change the password in Settings!", cfg["ADMIN_USERNAME"])

    app.extensions["fas"] = SimpleNamespace(db=db, settings=settings, attendance=attendance,
                                            embeddings=embeddings, camera=camera, engines=engines,
                                            recognition=recognition, reports=reports, crypto=crypto)
    app.jinja_env.globals["csrf_token"] = csrf_token

    # ------------------------------------------------------------ helpers
    def err(msg, code=400):
        return jsonify(ok=False, error=msg), code

    def user_dict(u: User) -> dict:               # NOTE: never includes face_embedding
        return {"id": u.id, "unique_id": u.unique_id, "full_name": u.full_name,
                "department": u.department, "email": u.email or "", "samples": u.sample_count,
                "created": u.created_at.strftime("%d %b %Y")}

    def all_users() -> list:
        with db.session() as s:
            return [user_dict(u) for u in s.scalars(select(User).order_by(User.full_name))]

    def reg_key() -> str:
        if "reg_token" not in session:
            session["reg_token"] = secrets.token_hex(8)
        return session["reg_token"]

    def get_buffer(create=True):
        now = time.time()
        with reg_lock:
            for k in [k for k, b in reg_buffers.items() if now - b["ts"] > 1800]:
                del reg_buffers[k]
            key = reg_key()
            if key not in reg_buffers and create:
                reg_buffers[key] = {"embs": [], "thumbs": [], "ts": now}
            if key in reg_buffers:
                reg_buffers[key]["ts"] = now
            return reg_buffers.get(key)

    # ------------------------------------------------------------ security hooks
    @app.before_request
    def _csrf_protect():
        if request.method in ("POST", "PUT", "DELETE", "PATCH") and not csrf_valid():
            if request.path.startswith("/api/"):
                return err("Invalid or missing CSRF token. Reload the page.", 400)
            abort(400, "Invalid or missing CSRF token")

    @app.after_request
    def _headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if not request.path.startswith("/static"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(500)
    def _errors(e):
        code = getattr(e, "code", 500)
        if request.path.startswith("/api/"):
            return err(getattr(e, "description", "Server error"), code)
        if code == 500:
            log.exception("Unhandled error")
        return render_template("error.html", code=code, message=getattr(e, "description", "")), code

    # ------------------------------------------------------------ auth
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            ip = request.remote_addr or "?"
            fails = login_failures.get(ip, (0, 0.0))
            if fails[0] >= cfg["LOGIN_MAX_FAILURES"] and time.time() - fails[1] < cfg["LOGIN_LOCK_SECONDS"]:
                flash("Too many failed attempts. Try again in a few minutes.", "danger")
                return render_template("login.html"), 429
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            with db.session() as s:
                adm = s.scalar(select(Admin).where(Admin.username == username))
                ok = bool(adm) and verify_password(password, adm.password_hash)
                adm_id = adm.id if adm else None
            if ok:
                login_failures.pop(ip, None)
                session.clear()
                csrf_token()                      # fresh CSRF token for the new session
                session["admin_id"], session["admin_name"] = adm_id, username
                session["default_pw"] = password == DEFAULT_PW_HINT
                session.permanent = True
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard"))
            login_failures[ip] = (fails[0] + 1, time.time())
            log.warning("Failed login for '%s' from %s", username, ip)
            flash("Invalid username or password.", "danger")
        return render_template("login.html")

    @app.get("/logout")
    def logout():
        recognition.stop()
        camera.stop()
        session.clear()
        return redirect(url_for("login"))

    # ------------------------------------------------------------ pages
    @app.get("/")
    @login_required
    def dashboard():
        return render_template("dashboard.html", stats=attendance.dashboard(), page="dashboard")

    @app.get("/register")
    @login_required
    def register_page():
        get_buffer()["embs"].clear()
        get_buffer()["thumbs"].clear()
        return render_template("register.html", page="register", cfg=settings.snapshot(),
                               departments=attendance.departments())

    @app.get("/recognition")
    @login_required
    def recognition_page():
        return render_template("recognition.html", page="recognition", status=recognition.status(),
                               cfg=settings.snapshot())

    @app.get("/attendance")
    @login_required
    def attendance_page():
        args = request.args.to_dict()
        view = args.get("report", "records")
        try:
            data = attendance.report_data(args)
            error = None
        except ValueError as exc:
            data, error = None, str(exc)
            flash(error, "warning")
        return render_template("attendance.html", page="attendance", data=data, view=view, args=args,
                               departments=attendance.departments(), sessions=attendance.list_sessions(),
                               users=all_users(), today=time.strftime("%Y-%m-%d"),
                               month=time.strftime("%Y-%m"))

    @app.get("/reports")
    @login_required
    def reports_page():
        return render_template("reports.html", page="reports", departments=attendance.departments(),
                               sessions=attendance.list_sessions(), users=all_users(),
                               today=time.strftime("%Y-%m-%d"), month=time.strftime("%Y-%m"),
                               first=time.strftime("%Y-%m-01"))

    @app.get("/users")
    @login_required
    def users_page():
        return render_template("users.html", page="users", users=all_users())

    @app.route("/settings", methods=["GET", "POST"])
    @login_required
    def settings_page():
        if request.method == "POST":
            form = request.form
            try:
                settings.update({
                    "recognition_threshold": form.get("recognition_threshold"),
                    "recognition_margin": form.get("recognition_margin"),
                    "liveness_enabled": "liveness_enabled" in form,
                    "camera_index": form.get("camera_index"),
                    "infer_interval": form.get("infer_interval"),
                    "reverify_seconds": form.get("reverify_seconds"),
                    "late_grace_minutes": form.get("late_grace_minutes"),
                    "min_samples": form.get("min_samples"),
                })
                flash("Settings saved. Changes apply immediately.", "success")
            except ValueError as exc:
                flash(str(exc), "danger")
            return redirect(url_for("settings_page"))
        return render_template("settings.html", page="settings", s=settings.all(),
                               sessions=attendance.list_sessions(), spec=SPEC)

    @app.post("/settings/password")
    @login_required
    def change_password():
        try:
            current = request.form.get("current_password", "")
            new = v.password(request.form.get("new_password", ""))
            if new != request.form.get("confirm_password", ""):
                raise ValueError("New passwords do not match")
            with db.session() as s:
                adm = s.get(Admin, session["admin_id"])
                if not verify_password(current, adm.password_hash):
                    raise ValueError("Current password is incorrect")
                adm.password_hash = hash_password(new)
            session["default_pw"] = False
            log.info("Admin password changed")
            flash("Password updated.", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("settings_page"))

    @app.post("/settings/sessions")
    @login_required
    def sessions_create():
        f = request.form
        try:
            attendance.create_session(f.get("name"), f.get("session_date"), f.get("start_time"), f.get("end_time"))
            flash("Session created.", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("settings_page"))

    @app.post("/settings/sessions/<int:sid>/activate")
    @login_required
    def sessions_activate(sid):
        try:
            attendance.activate_session(sid)
            flash("Session activated - new attendance will be recorded under it.", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("settings_page"))

    @app.post("/settings/sessions/<int:sid>/delete")
    @login_required
    def sessions_delete(sid):
        try:
            attendance.delete_session(sid)
            flash("Session deleted.", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("settings_page"))

    # ------------------------------------------------------------ camera + video
    @app.post("/api/camera/start")
    @login_required
    def api_camera_start():
        try:
            camera.start(index=settings.snapshot().camera_index)
            return jsonify(ok=True)
        except CameraError as exc:
            log.error("Camera start failed: %s", exc)
            return err(str(exc), 503)

    @app.post("/api/camera/stop")
    @login_required
    def api_camera_stop():
        recognition.stop()
        camera.stop()
        return jsonify(ok=True)

    @app.get("/video_feed")
    @login_required
    def video_feed():
        def gen():
            while camera.running:
                jpg = (recognition.latest_jpeg() if recognition.running else None) or camera.jpeg()
                if jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.04)
        if not camera.running:
            return err("Camera is not running", 409)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # ------------------------------------------------------------ recognition API
    @app.post("/api/recognition/start")
    @login_required
    def api_recognition_start():
        try:
            if not camera.running:
                camera.start(index=settings.snapshot().camera_index)
            recognition.start()
            return jsonify(ok=True, status=recognition.status())
        except CameraError as exc:
            return err(str(exc), 503)
        except EngineUnavailable as exc:
            log.error("Engine unavailable: %s", exc)
            return err(str(exc), 503)

    @app.post("/api/recognition/stop")
    @login_required
    def api_recognition_stop():
        recognition.stop()
        camera.stop()
        return jsonify(ok=True)

    @app.get("/api/recognition/events")
    @login_required
    def api_recognition_events():
        since = request.args.get("since", 0, type=int)
        return jsonify(ok=True, events=recognition.events_since(since), status=recognition.status())

    # ------------------------------------------------------------ registration API
    @app.post("/api/register/capture")
    @login_required
    def api_register_capture():
        if not camera.running:
            return err("Camera is not running. Click 'Start camera' first.", 409)
        frame = camera.read()
        if frame is None:
            return err("No frame available from the camera yet.", 409)
        cfg_ = settings.snapshot()
        try:
            engine = engines.get()
        except EngineUnavailable as exc:
            return err(str(exc), 503)
        faces = [f for f in engine.detect(frame, cfg_.detect_width, 0.92) if f.width >= cfg_.min_face_px]
        if not faces:
            return err("No face detected. Face the camera in good light and move closer.", 422)
        if len(faces) > 1:
            return err("Multiple faces detected. Only the person registering should be in view.", 422)
        crop = crop_face(frame, faces[0].box)
        if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 25:
            return err("Image is too blurry. Hold still and try again.", 422)
        emb = engine.embed(frame, faces)[0]
        buf = get_buffer()
        if not buf["embs"]:                                    # first sample: block duplicate faces
            m = embeddings.match(emb, cfg_.recognition_threshold + 0.05, 0.0)
            if m.user:
                return err(f"This face is already registered as {m.user['full_name']} ({m.user['unique_id']}).", 409)
        if len(buf["embs"]) >= 10:
            return err("Maximum of 10 samples reached.", 409)
        thumb = cv2.resize(crop, (112, 112))
        ok, jpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        buf["embs"].append(emb)
        buf["thumbs"].append(jpg.tobytes())
        return jsonify(ok=True, count=len(buf["embs"]), needed=cfg_.min_samples,
                       thumb="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode())

    @app.post("/api/register/reset")
    @login_required
    def api_register_reset():
        buf = get_buffer()
        buf["embs"].clear()
        buf["thumbs"].clear()
        return jsonify(ok=True)

    @app.post("/api/register")
    @login_required
    def api_register():
        data = request.get_json(silent=True) or {}
        try:
            uid = v.unique_id(data.get("unique_id"))
            name = v.full_name(data.get("full_name"))
            dept = v.department(data.get("department"))
            mail = v.email(data.get("email"))
        except ValueError as exc:
            return err(str(exc), 422)
        if data.get("consent") is not True:
            return err("Consent is required to store face data.", 422)
        buf = get_buffer()
        need = settings.snapshot().min_samples
        if len(buf["embs"]) < need:
            return err(f"Capture at least {need} face samples (have {len(buf['embs'])}).", 422)
        with db.session() as s:
            if s.scalar(select(User.id).where(User.unique_id == uid)):
                return err(f"ID '{uid}' is already registered.", 409)
            user = User(unique_id=uid, full_name=name, department=dept, email=mail,
                        face_embedding=crypto.encrypt_array(np.vstack(buf["embs"])),
                        sample_count=len(buf["embs"]), consent_at=datetime.now())
            try:
                s.add(user)
                s.flush()
            except IntegrityError:
                s.rollback()
                return err(f"ID '{uid}' is already registered.", 409)
            (cfg["FACES_DIR"] / f"{user.id}.jpg").write_bytes(buf["thumbs"][0])
            new_id = user.id
        buf["embs"].clear()
        buf["thumbs"].clear()
        embeddings.refresh()
        log.info("Registered user %s (%s) with %d samples", uid, name, need)
        return jsonify(ok=True, id=new_id, redirect=url_for("users_page"))

    # ------------------------------------------------------------ users API
    @app.put("/api/users/<int:uid>")
    @login_required
    def api_user_update(uid):
        data = request.get_json(silent=True) or {}
        try:
            name, dept, mail = v.full_name(data.get("full_name")), v.department(data.get("department")), v.email(data.get("email"))
        except ValueError as exc:
            return err(str(exc), 422)
        with db.session() as s:
            u = s.get(User, uid)
            if not u:
                return err("User not found", 404)
            u.full_name, u.department, u.email = name, dept, mail
        embeddings.refresh()
        return jsonify(ok=True)

    @app.delete("/api/users/<int:uid>")
    @login_required
    def api_user_delete(uid):
        with db.session() as s:
            u = s.get(User, uid)
            if not u:
                return err("User not found", 404)
            s.delete(u)
        (cfg["FACES_DIR"] / f"{uid}.jpg").unlink(missing_ok=True)
        embeddings.refresh()
        log.info("Deleted user %s and their face data", uid)
        return jsonify(ok=True)

    @app.get("/users/<int:uid>/photo")
    @login_required
    def user_photo(uid):
        p = cfg["FACES_DIR"] / f"{uid}.jpg"
        if p.exists():
            return send_file(p, mimetype="image/jpeg")
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="112" height="112"><rect width="112" height="112" '
               'fill="#dbe4f3"/><circle cx="56" cy="44" r="20" fill="#8aa0c4"/><rect x="22" y="70" width="68" '
               'height="40" rx="20" fill="#8aa0c4"/></svg>')
        return Response(svg, mimetype="image/svg+xml")

    # ------------------------------------------------------------ attendance API (manual correction)
    @app.post("/api/attendance")
    @login_required
    def api_attendance_add():
        d = request.get_json(silent=True) or {}
        try:
            rid = attendance.add_manual(int(d.get("user_id") or 0), d.get("date"), d.get("time"),
                                        d.get("status", "Present"),
                                        int(d["session_id"]) if str(d.get("session_id") or "").isdigit() else None)
            log.info("Manual attendance %s added by %s", rid, session.get("admin_name"))
            return jsonify(ok=True, id=rid)
        except (ValueError, TypeError) as exc:
            return err(str(exc), 422)

    @app.put("/api/attendance/<int:rid>")
    @login_required
    def api_attendance_update(rid):
        d = request.get_json(silent=True) or {}
        try:
            attendance.update_record(rid, d.get("status"), d.get("date"), d.get("time"))
            log.info("Attendance %s corrected by %s", rid, session.get("admin_name"))
            return jsonify(ok=True)
        except ValueError as exc:
            return err(str(exc), 422)

    @app.delete("/api/attendance/<int:rid>")
    @login_required
    def api_attendance_delete(rid):
        try:
            attendance.delete_record(rid)
            log.info("Attendance %s deleted by %s", rid, session.get("admin_name"))
            return jsonify(ok=True)
        except ValueError as exc:
            return err(str(exc), 404)

    @app.get("/api/dashboard")
    @login_required
    def api_dashboard():
        return jsonify(ok=True, **attendance.dashboard())

    # ------------------------------------------------------------ exports
    @app.get("/reports/export/<fmt>")
    @login_required
    def export_report(fmt):
        if fmt not in ("csv", "xlsx", "pdf"):
            abort(404)
        try:
            data = attendance.report_data(request.args.to_dict())
        except ValueError as exc:
            flash(str(exc), "warning")
            return redirect(request.referrer or url_for("reports_page"))
        path = reports.export(data, fmt)
        return send_file(path, as_attachment=True, download_name=path.name)

    return app


if __name__ == "__main__":
    application = create_app()
    cfg_ = application.config
    print(f"\n  Smart Attendance System running at http://{cfg_['HOST']}:{cfg_['PORT']}\n"
          f"  Default login: {cfg_['ADMIN_USERNAME']} / {cfg_['ADMIN_PASSWORD']}  (change it in Settings)\n")
    application.run(host=cfg_["HOST"], port=cfg_["PORT"], debug=False, threaded=True, use_reloader=False)
