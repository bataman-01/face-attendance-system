# FaceAttend - Face Recognition Attendance Management System

A complete, working attendance system: register people with a webcam, recognise them live,
mark attendance automatically, and manage everything from a web dashboard with CSV / Excel / PDF reports.

**Stack:** Python 3.10-3.12 · OpenCV · FaceNet (facenet-pytorch: MTCNN + InceptionResnetV1) · Flask · SQLAlchemy + SQLite · Pandas · OpenPyXL · ReportLab · Bootstrap 5 · Chart.js

---

## 1. Architecture - how the pieces talk

```
 Browser (HTML/CSS/JS, Bootstrap, Chart.js)
    │  pages (Jinja)           JSON API (fetch + CSRF token)         MJPEG stream (/video_feed)
    ▼                                  ▼                                   ▲
 ┌──────────────────────────────  Flask  (app.py)  ───────────────────────┴──────────────┐
 │  auth + CSRF + validation + routes                                                      │
 └───────┬───────────────────────┬───────────────────────────┬────────────────────────────┘
         │                       │                           │
 ┌───────▼────────┐   ┌──────────▼───────────┐   ┌───────────▼─────────────┐
 │ attendance/    │   │ recognition/          │   │ services/               │
 │ attendance_    │   │ camera.py  (OpenCV    │   │ settings_service (DB)   │
 │  manager.py    │◄──┤   thread, newest frame)│   │ security (hash, CSRF,   │
 │ report_        │   │ live_service.py       │   │   Fernet encryption)    │
 │  generator.py  │   │   detect → track →    │   │ validators              │
 └───────┬────────┘   │   embed → match →     │   └─────────────────────────┘
         │            │   liveness → mark     │
         │            │ face_detector (MTCNN) │
         │            │ face_recognizer (FaceNet 512-d)
         │            │ embedding_manager (cosine match, in-memory index)
         │            └──────────┬────────────┘
 ┌───────▼──────────────────────▼───────┐
 │ database/  SQLAlchemy ORM → SQLite     │  users · attendance · sessions · settings · admins
 └────────────────────────────────────────┘
```

**Live recognition flow**
1. `CameraService` (OpenCV, background thread) always keeps only the newest webcam frame.
2. `RecognitionService` (another thread) runs every ~0.2 s: MTCNN detects all faces → a tiny IoU tracker follows them between frames.
3. Only faces that need identification are embedded by FaceNet (512-d). A tracked, already-identified face is *not* re-embedded until `re-verify` seconds pass - this is the CPU optimisation.
4. The embedding is compared (cosine similarity) with every registered sample. Accepted only if `score ≥ threshold` **and** it beats the runner-up user by `margin`; it must repeat for `confirm_frames` consecutive checks.
5. Liveness: the person must blink (Haar eye detector + state machine). Then `AttendanceManager.mark_attendance` writes the record. A database unique constraint `(user, session, day)` guarantees **no duplicates**, even in a race.
6. The annotated frames (boxes, name, ID, similarity, status) are streamed to the browser as MJPEG; events are polled via `/api/recognition/events`.

Attendance can only be created from the **server-side live camera** - there is no photo-upload endpoint.

---

## 2. Project structure
```
face_attendance_system/
├── app.py                     # Flask app: routes, auth, wiring
├── config.py                  # paths / env configuration
├── requirements.txt
├── run_windows.bat            # one-click setup + start (Windows)
├── database/    models.py  db.py
├── recognition/ camera.py  face_detector.py  face_recognizer.py
│                embedding_manager.py  liveness.py  live_service.py
├── attendance/  attendance_manager.py  report_generator.py
├── services/    settings_service.py  security.py  validators.py
├── templates/   base, login, dashboard, register, recognition, attendance, reports, users, settings, error
├── static/      css/style.css  js/main.js  images/
├── data/        attendance.db, face_data.key, faces/ (created on first run)
├── exports/     generated reports
├── logs/        app.log
└── tests/       43 automated tests
```

---

## 3. Install & run on Windows (step by step)

**Prerequisites**
- Windows 10/11 with a webcam.
- **Python 3.10, 3.11 or 3.12** (64-bit) from python.org - tick *"Add python.exe to PATH"*. *(Python 3.13 is not supported by the pinned PyTorch.)*
- Internet connection for the first run (downloads ~200 MB of packages and ~110 MB FaceNet weights; the browser also loads Bootstrap/Chart.js from a CDN).

**Option A - one click:** double-click `run_windows.bat`.

**Option B - manual (PowerShell or CMD):**
```powershell
cd path\to\face_attendance_system
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
Open **http://127.0.0.1:5000** and sign in with **admin / admin123**, then change the password in *Settings → Admin password*.

**Optional environment variables** (set before `python app.py`): `ADMIN_USERNAME`, `ADMIN_PASSWORD` (only used the first time), `FAS_PORT`, `FAS_DEVICE=cuda` (if you have an NVIDIA GPU + CUDA PyTorch).

### First use
1. **Register User** → *Start camera* → capture 3-5 samples (the page tells you which pose) → fill the form → tick consent → *Register*.
2. **Settings → Attendance sessions** → create/activate a class session (a "General Session" exists by default).
3. **Face Recognition** → *Start recognition*. Recognised people blink once → "Attendance marked".
4. **Dashboard / Attendance Records / Reports** → view, search, correct, export.

---

## 4. Features checklist
| Area | Implemented |
|---|---|
| Registration | name, unique ID, department, email, multi-angle webcam samples, consent checkbox + privacy notice, duplicate-ID **and duplicate-face** prevention, blur / no-face / multi-face rejection |
| Recognition | start/stop camera, multi-face, name + ID + similarity overlay, "Unknown", configurable threshold, identity tracking (no re-processing every frame), CPU-friendly |
| Attendance | automatic, timestamped, Present / Late / Excused, no duplicates per session per day, sessions with start/end/date, late-after rule, manual add / edit / delete |
| Dashboard | totals, present, absent, percentage, 14-day chart, department chart, recent records (auto-refresh) |
| Records | search name/ID, filter date/department/session/status, daily roster (with absentees), monthly summary, individual history |
| Exports | CSV, Excel (styled, filters, frozen header), PDF (branded, paginated) |
| Security | admin login, CSRF, login lock-out, hashed password, embeddings encrypted at rest (Fernet) and never in any API, parameterised ORM queries, input validation, audit log lines |

---

## 5. Tuning accuracy
| Symptom | Fix (Settings page) |
|---|---|
| Registered person shows "Unknown" | lower threshold (try 0.55), re-register in good light with all poses |
| Wrong person recognised | raise threshold (0.65-0.70) and/or margin (0.08) |
| Laggy video | raise *Detection interval* to 0.3-0.5 s, close other apps |
| Liveness is annoying / glasses fail | turn liveness off for trusted environments |

Rule of thumb: the system is only as good as the registration samples - capture them in the same lighting where it will be used.

---

## 6. Testing
```powershell
pytest -q          # 43 automated tests
```
Automated tests use a deterministic fake face engine (no GPU/webcam needed) and cover: registration (+validation, duplicates, consent), recognising a registered person, "Unknown", multiple faces, automatic marking, no-duplicate attendance, timestamps / late status / closed sessions, look-alike rejection, blink liveness, search & filters, daily / monthly views, CSV / XLSX / PDF export, camera / engine / database failures, authentication, CSRF, lock-out, manual correction, sessions, settings validation and rendering of every page.

**Manual webcam check (do this before your demo):**
1. Register yourself → recognition shows your name + ID in a green box → blink → success toast.
2. Show a different person / a photo of a stranger → red box, "Unknown".
3. Two registered people in frame → both are labelled and marked.
4. Hold your photo on a phone/printout → never marked without a blink.
5. Cover the camera / unplug it → the page shows a clear camera error.

---

## 7. Troubleshooting
- **`Could not open camera`** - close Zoom/Teams/browser tabs using the camera; try *Settings → Camera index* = 1; allow camera access in Windows *Privacy → Camera → Let desktop apps access your camera*.
- **`pip install` fails on torch / facenet-pytorch** - use Python 3.10-3.12 (`py -0` lists versions) in a fresh venv.
- **First recognition takes long** - FaceNet weights (~110 MB) download once to `%USERPROFILE%\.cache\torch`.
- **Proxy / offline college network** - download the weights file `20180402-114759-vggface2.pt` from the facenet-pytorch GitHub release on another machine and copy it to `%USERPROFILE%\.cache\torch\checkpoints\`.
- **Port in use** - set `FAS_PORT=5050`.

---

## 8. Limitations (be upfront about these in your viva)
- The blink liveness check stops photos and static images, **not** a video replayed on a phone or a 3-D mask. For production, add a trained anti-spoofing CNN (e.g. Silent-Face-Anti-Spoofing) or depth/IR hardware.
- Haar-based blink detection is weaker with glasses, extreme angles or poor light.
- Accuracy of FaceNet (VGGFace2) drops for very small/blurred faces, strong side views and large lighting changes.
- Designed for a single admin and one camera on one machine (SQLite + Flask development server). For deployment use a production WSGI server, HTTPS and a real database.
- Biometric data is sensitive - follow your institution's policy and local law (e.g. India's DPDP Act 2023): get consent, minimise retention, protect `data/face_data.key`.

## 9. Possible extensions
Silent anti-spoofing model · email/SMS notifications · multiple cameras / RTSP · role-based admins · Docker + PostgreSQL · ONNX/OpenVINO for faster CPU inference.
