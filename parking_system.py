import math
import os
import hmac
import queue
import secrets
from functools import wraps
import sqlite3
import threading
import time
from datetime import datetime, timedelta

import numpy as np
import requests
from flask import Flask, redirect, render_template_string, request, url_for, jsonify, session

# ==================== CONFIGURATION ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "parking.db")
MODEL_FILE = os.path.join(BASE_DIR, "parking_model.pkl")

# Set False once ESP32 publishes directly to Blynk (never run two clients on one token)
ENABLE_DIRECT_BLYNK = True
ENABLE_EXTRA_AI_PINS = False  # Flip True after creating V12 (String) and V13 (Integer 0-100) in Blynk
BLYNK_SERVER = "sgp1.blynk.cloud"       # Check Blynk.Console region if HTTP 308 appears
# Supply the rotated token through the BLYNK_TOKEN environment variable; never hard-code it.
BLYNK_TOKEN = os.environ.get("BLYNK_TOKEN", "")
BLYNK_POLL_INTERVAL = 1.5               # Poll V11 while payment is pending; set Blynk widget to Switch mode

USE_SERIAL = False          # Keep False for software simulation; True when ESP32 is connected
SERIAL_PORT = "COM4"        # Verify in Windows Device Manager -> Ports (COM & LPT)
BAUD_RATE = 115200
IR_ACTIVE_LEVEL = 1         # 1 if STM32 sends 1=detected; change to 0 if raw active-LOW LM393

FLASK_HOST = "127.0.0.1"    # Laptop-only safe default; use "0.0.0.0" only if phone needs LAN
DEMO_TIME_SCALE = True      # True: 10 real seconds = 60 demo minutes (1 billed hour)
RATE_PER_HOUR = 2.00
PENDING_ENTRY_TIMEOUT_SEC = 60

OPEN_STATES = ("ACTIVE", "PAYMENT_PENDING", "EXIT_AUTHORIZED")

# ==================== AI MODEL (LAZY BACKGROUND LOAD) ====================
ai_bundle = None
ai_load_status = "NOT_STARTED"   # NOT_STARTED, LOADING, READY, UNAVAILABLE
_ai_model_lock = threading.Lock()
_ai_loader_started = False
AI_FORECAST_INTERVAL_SEC = 15
AI_EVALUATION_INTERVAL_SEC = 30


def load_ai_model():
    """Load the trained model in a daemon thread so Waitress can start promptly."""
    global ai_bundle, ai_load_status
    with _ai_model_lock:
        if ai_load_status in ("LOADING", "READY"):
            return
        ai_load_status = "LOADING"

    if not os.path.exists(MODEL_FILE):
        with _ai_model_lock:
            ai_load_status = "UNAVAILABLE"
        print(f"[AI WARN] Missing {MODEL_FILE}; run train_ai.py to generate Stage 2 models.")
        return

    try:
        import joblib
        loaded = joblib.load(MODEL_FILE)
        if not (
            isinstance(loaded, dict)
            and loaded.get("schema_version") == 2
            and hasattr(loaded.get("regressor"), "predict")
            and hasattr(loaded.get("classifier"), "predict_proba")
        ):
            raise ValueError("Expected Stage 2 bundle (schema_version=2). Run train_ai.py first.")
        with _ai_model_lock:
            ai_bundle = loaded
            ai_load_status = "READY"
        metrics = loaded.get("metrics", {})
        print(
            f"[AI] Loaded Stage 2 RF pair ({loaded.get('horizon_minutes', 30)}m ahead, "
            f"MAE={metrics.get('mae_pct')}%, F1={metrics.get('cls_f1')}) from {MODEL_FILE}"
        )
    except Exception as exc:
        with _ai_model_lock:
            ai_bundle = None
            ai_load_status = "UNAVAILABLE"
        print(f"[AI WARN] Stage 2 model unavailable; parking control still runs: {exc}")


# ==================== SHARED STATE & LOCKS ====================
# Lock order (never invert):
#   entry_lock         -> lock
#   exit_checkout_lock -> lock
#   ser_lock           (leaf lock, never acquires other locks)
#   lock               (never held during SQLite, HTTP, or serial I/O)
app = Flask(__name__)
if os.environ.get("TRUST_PROXY", "0") == "1":
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    print("[PROXY] ProxyFix enabled (x_for=1, x_proto=1, x_host=1)")
# Set FLASK_SECRET_KEY and ADMIN_PASSWORD in the environment before LAN use.
# A temporary secret is generated only to keep local development usable.
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(os.environ.get("COOKIE_SECURE", "0") == "1"),
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
)
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")

def csrf_token_value():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token

@app.before_request
def protect_post_requests_with_csrf():
    if request.method == "POST":
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        expected = session.get("_csrf_token", "")
        valid = (
            bool(expected)
            and bool(supplied)
            and hmac.compare_digest(
                str(supplied).encode("utf-8"),
                str(expected).encode("utf-8"),
            )
        )
        if not valid:
            msg = "CSRF validation failed. Refresh the page and try again."
            if request.path.startswith("/api/"):
                return jsonify({"error": msg}), 400
            return (msg, 400)

def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        session.permanent = True
        return view(*args, **kwargs)
    return wrapped

lock = threading.Lock()
entry_lock = threading.Lock()
exit_checkout_lock = threading.Lock()
ser_lock = threading.Lock()
ser = None

state = {
    "bays": [0, 0, 0, 0],         # 0 = Empty, 1 = Occupied
    "hw_free_mismatch": False,    # True when latest P: FREE value disagreed with B1..B4
    "hw_free_reported": None,     # Raw FREE value from latest P: packet
    "hw_synced": not USE_SERIAL,  # False in serial mode until first valid P:/S: packet arrives
    "gate_in": 0,                 # 0 = Closed, 1 = Open
    "gate_in_gen": 0,             # Invalidates stale simulation gate-close timers
    "gate_out": 0,                # 0 = Closed, 1 = Open
    "ir1": 0,                     # Normalized: 1 = vehicle detected, 0 = clear
    "ir2": 0,
    "prev_ir1": None,             # Used for rising/falling edge detection
    "prev_ir2": None,
    "entry_scan_requested": False,
    "exit_scan_requested": False,
    "ai_risk": "LOW RISK",
    "pred_occ_pct": None,         # 30-min forecast occupancy % (0..100)
    "pred_bays": None,            # 30-min forecast occupied bays (0.00..4.00)
    "fullness_prob": None,        # P(occupancy >= 80% in 30 min) as %
    "ai_clamped_note": "",
    "sim_hour": None,             # None = real laptop clock
    "ai_debug": "Waiting for prediction...",
    "pending_entry": None,        # {"session_id", "vehicle_id", "baseline_bays", "created_ts",
                                  #  "ambiguous", "assigning", "gate_cmd_accepted", "ack_status"}
    "pending_exit": None,         # {"session_id", "vehicle_id", "bay", "duration_str", "fee"}
    "exit_authorized": None,      # {"session_id", "vehicle_id", "bay", "ir2_cleared",
                                  #  "gate_cmd_accepted", "ack_status", "missing_bay_warned"}
    "payment_in_progress": False,
    "exit_in_progress": False,
    "last_event": "System started (4-state, 4-timestamp + cancelled_at flow).",
}

# ==================== SQLITE DATABASE ====================
def get_conn():
    """Open a short-lived SQLite connection with safe concurrent-read settings."""
    conn = sqlite3.connect(DB_FILE, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db():
    conn = get_conn()
    try:
        # Set WAL once during initialization, not on every request connection.
        journal_mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint=1000")
        print(f"[DB] SQLite journal_mode={journal_mode}, synchronous=NORMAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS parking_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id TEXT NOT NULL,
                bay_number INTEGER,
                entry_time TEXT NOT NULL,
                billing_time TEXT,
                payment_time TEXT,
                exit_time TEXT,
                cancelled_at TEXT,
                duration_minutes REAL,
                parking_fee REAL,
                payment_status TEXT NOT NULL,
                session_status TEXT NOT NULL
            )
        """)

        # Safe migrations for existing parking.db created with earlier schemas
        cols = {row[1] for row in conn.execute("PRAGMA table_info(parking_sessions)").fetchall()}
        if "billing_time" not in cols:
            conn.execute("ALTER TABLE parking_sessions ADD COLUMN billing_time TEXT")
            conn.execute(
                """UPDATE parking_sessions
                   SET billing_time = exit_time
                   WHERE billing_time IS NULL AND exit_time IS NOT NULL"""
            )
            print("[DB] Migrated parking_sessions: added billing_time column.")

        if "payment_time" not in cols:
            conn.execute("ALTER TABLE parking_sessions ADD COLUMN payment_time TEXT")
            conn.execute(
                """UPDATE parking_sessions
                   SET payment_time = billing_time
                   WHERE payment_time IS NULL AND payment_status = 'PAID'"""
            )
            print("[DB] Migrated parking_sessions: added payment_time column.")

        if "cancelled_at" not in cols:
            conn.execute("ALTER TABLE parking_sessions ADD COLUMN cancelled_at TEXT")
            conn.execute(
                """UPDATE parking_sessions
                   SET cancelled_at = exit_time, exit_time = NULL
                   WHERE session_status = 'CANCELLED'
                     AND cancelled_at IS NULL
                     AND exit_time IS NOT NULL"""
            )
            print("[DB] Migrated parking_sessions: added cancelled_at column.")

        # Supporting indexes keep dashboard polling and session lookups fast as history grows.
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_status_id ON parking_sessions(session_status, session_id DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_status_vehicle ON parking_sessions(session_status, vehicle_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_status_bay ON parking_sessions(session_status, bay_number)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_entry_time ON parking_sessions(entry_time)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_vehicle_latest ON parking_sessions(vehicle_id, session_id DESC)")

        # Normalize legacy mixed-case status values from v1
        conn.execute("UPDATE parking_sessions SET session_status='ACTIVE' WHERE session_status='Active'")
        conn.execute("UPDATE parking_sessions SET session_status='COMPLETED' WHERE session_status='Completed'")

        # Fail fast if duplicate unfinished sessions prevent required unique indexes
        dup_vehicles = conn.execute(
            """SELECT vehicle_id, COUNT(*) AS cnt FROM parking_sessions
               WHERE session_status IN (?, ?, ?)
               GROUP BY vehicle_id HAVING cnt > 1""",
            OPEN_STATES,
        ).fetchall()
        if dup_vehicles:
            details = ", ".join(f"{r['vehicle_id']} ({r['cnt']})" for r in dup_vehicles)
            raise RuntimeError(
                f"Cannot enforce unique open-vehicle index. Duplicate unfinished vehicle sessions: {details}. "
                "Resolve them in parking.db before restarting."
            )

        dup_bays = conn.execute(
            """SELECT bay_number, COUNT(*) AS cnt FROM parking_sessions
               WHERE bay_number IS NOT NULL AND session_status IN (?, ?, ?)
               GROUP BY bay_number HAVING cnt > 1""",
            OPEN_STATES,
        ).fetchall()
        if dup_bays:
            details = ", ".join(f"Bay {r['bay_number']} ({r['cnt']})" for r in dup_bays)
            raise RuntimeError(
                f"Cannot enforce unique open-bay index. Duplicate unfinished bay assignments: {details}. "
                "Resolve them in parking.db before restarting."
            )

        dup_unassigned = conn.execute(
            """SELECT COUNT(*) AS cnt FROM parking_sessions
               WHERE bay_number IS NULL AND session_status = 'ACTIVE'"""
        ).fetchone()["cnt"]
        if dup_unassigned > 1:
            raise RuntimeError(
                f"Cannot enforce single unassigned-entry index. Found {dup_unassigned} "
                "ACTIVE sessions with bay_number IS NULL. Resolve them in parking.db before restarting."
            )

        dup_exits = conn.execute(
            """SELECT COUNT(*) AS cnt FROM parking_sessions
               WHERE session_status IN ('PAYMENT_PENDING', 'EXIT_AUTHORIZED')"""
        ).fetchone()["cnt"]
        if dup_exits > 1:
            raise RuntimeError(
                f"Cannot enforce single exit-transaction index. Found {dup_exits} "
                "sessions in PAYMENT_PENDING/EXIT_AUTHORIZED. Resolve them in parking.db before restarting."
            )

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_per_vehicle
            ON parking_sessions(vehicle_id)
            WHERE session_status IN ('ACTIVE', 'PAYMENT_PENDING', 'EXIT_AUTHORIZED')
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_per_bay
            ON parking_sessions(bay_number)
            WHERE bay_number IS NOT NULL
              AND session_status IN ('ACTIVE', 'PAYMENT_PENDING', 'EXIT_AUTHORIZED')
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_unassigned_entry
            ON parking_sessions(session_status)
            WHERE bay_number IS NULL AND session_status = 'ACTIVE'
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_exit_transaction
            ON parking_sessions((session_status IS NOT NULL))
            WHERE session_status IN ('PAYMENT_PENDING', 'EXIT_AUTHORIZED')
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS ai_predictions (
                pred_id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_at TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                occupied_bays INTEGER NOT NULL,
                occ_change_30m REAL NOT NULL,
                effective_hour REAL NOT NULL,
                hour_clamped INTEGER NOT NULL,
                pred_occ_pct REAL NOT NULL,
                pred_bays REAL NOT NULL,
                prob_full_pct REAL NOT NULL,
                risk_label TEXT NOT NULL,
                sim_mode INTEGER NOT NULL,
                actual_occ_pct REAL,
                actual_bays INTEGER,
                evaluated_at TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_predictions_pending_due ON ai_predictions(evaluated_at, predicted_at) WHERE evaluated_at IS NULL")
        conn.commit()
    finally:
        conn.close()

def restore_runtime_state():
    """Rebuilds in-memory parking state from unfinished SQLite sessions after restart."""
    conn = get_conn()
    try:
        rows = conn.execute(
            """SELECT * FROM parking_sessions
               WHERE session_status IN (?, ?, ?)
               ORDER BY session_id ASC""",
            OPEN_STATES,
        ).fetchall()
    finally:
        conn.close()

    bays = [0, 0, 0, 0]
    pending_entry = None
    pending_exit = None
    exit_authorized = None
    warnings = []
    now_mono = time.monotonic()

    for r in rows:
        bay = r["bay_number"]
        status = r["session_status"]
        if bay in (1, 2, 3, 4):
            bays[bay - 1] = 1

        if status == "ACTIVE" and bay is None:
            if pending_entry is None:
                try:
                    entry_dt = datetime.strptime(r["entry_time"], "%Y-%m-%d %H:%M:%S")
                    age_sec = max(0.0, (datetime.now() - entry_dt).total_seconds())
                except (TypeError, ValueError):
                    age_sec = 0.0
                pending_entry = {
                    "session_id": r["session_id"],
                    "vehicle_id": r["vehicle_id"],
                    "baseline_bays": list(bays),
                    "created_ts": now_mono - age_sec,
                    "ambiguous": True,
                    "assigning": False,
                    "gate_cmd_accepted": not USE_SERIAL,
                    "ack_status": "RESTORED - manual bay assignment required",
                }
            else:
                warnings.append(f"extra unassigned ACTIVE session #{r['session_id']} ({r['vehicle_id']})")

        elif status == "PAYMENT_PENDING":
            if pending_exit is None:
                dur_mins = float(r["duration_minutes"] or 0.0)
                hrs = int(dur_mins // 60)
                mins = int(dur_mins % 60)
                pending_exit = {
                    "session_id": r["session_id"],
                    "vehicle_id": r["vehicle_id"],
                    "bay": bay,
                    "duration_str": f"{hrs:02d}:{mins:02d}",
                    "fee": float(r["parking_fee"] or 0.0),
                }
            else:
                warnings.append(f"extra PAYMENT_PENDING session #{r['session_id']} ({r['vehicle_id']})")

        elif status == "EXIT_AUTHORIZED":
            if exit_authorized is None:
                exit_authorized = {
                    "session_id": r["session_id"],
                    "vehicle_id": r["vehicle_id"],
                    "bay": bay,
                    "ir2_cleared": False,
                    "gate_cmd_accepted": not USE_SERIAL,
                    "ack_status": "SIM" if not USE_SERIAL else "RESTORED - resend if gate closed",
                    "missing_bay_warned": False,
                }
            else:
                warnings.append(f"extra EXIT_AUTHORIZED session #{r['session_id']} ({r['vehicle_id']})")

    if pending_entry is not None:
        pending_entry["baseline_bays"] = list(bays)

    with lock:
        state["bays"] = bays
        state["hw_synced"] = not USE_SERIAL
        state["pending_entry"] = pending_entry
        state["pending_exit"] = pending_exit
        state["exit_authorized"] = exit_authorized
        if not USE_SERIAL and exit_authorized is not None:
            state["gate_out"] = 1
        if warnings:
            state["last_event"] = "RESTORE WARNING: " + "; ".join(warnings)
            print(f"[RESTORE WARN] {state['last_event']}")
        elif rows:
            extra = " (manual bay assignment required for restored entry)" if pending_entry else ""
            state["last_event"] = (
                f"Restored {len(rows)} unfinished session(s) from SQLite "
                f"(occupied bays: {[i+1 for i, b in enumerate(bays) if b == 1]}){extra}."
            )
            print(f"[RESTORE] {state['last_event']}")

def get_sessions():
    conn = get_conn()
    try:
        rows = conn.execute(
            """SELECT * FROM parking_sessions
               WHERE session_id IN (
                   SELECT session_id FROM (
                       SELECT session_id FROM parking_sessions
                       ORDER BY session_id DESC LIMIT 20
                   )
                   UNION
                   SELECT session_id FROM parking_sessions
                   WHERE session_status IN (?, ?, ?)
               )
               ORDER BY session_id DESC""",
            OPEN_STATES,
        ).fetchall()
    finally:
        conn.close()

    enriched = []
    for r in rows:
        item = dict(r)
        try:
            entry_dt = datetime.strptime(item["entry_time"], "%Y-%m-%d %H:%M:%S")
            item["entry_ms"] = int(entry_dt.timestamp() * 1000)
        except (TypeError, ValueError):
            item["entry_ms"] = 0
        enriched.append(item)
    return enriched

def log_ai_prediction(
    occupied: int,
    change_30m: float,
    eff_hour: float,
    hour_clamped: int,
    pred_occ_pct: float,
    pred_bays: float,
    prob_full_pct: float,
    risk_label: str,
    horizon_min: int = 30,
):
    conn = get_conn()
    try:
        conn.execute(
            """INSERT INTO ai_predictions
               (predicted_at, horizon_min, occupied_bays, occ_change_30m,
                effective_hour, hour_clamped, pred_occ_pct, pred_bays,
                prob_full_pct, risk_label, sim_mode)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                horizon_min,
                occupied,
                round(change_30m, 4),
                round(eff_hour, 2),
                hour_clamped,
                pred_occ_pct,
                pred_bays,
                prob_full_pct,
                risk_label,
                int(DEMO_TIME_SCALE),
            ),
        )
        conn.commit()
    except sqlite3.Error as e:
        print(f"[AI DB WARN] Could not log prediction: {e}")
    finally:
        conn.close()

def evaluate_due_predictions():
    """Evaluate only forecasts whose 30-minute horizon has elapsed."""
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    # The current Stage 2 bundle is trained for a 30-minute horizon. Filtering
    # in SQL prevents repeatedly scanning all newer, still-pending forecasts.
    due_cutoff = (now_dt - timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S")
    with lock:
        occ_now = state["bays"].count(1)
        occ_pct_now = round((occ_now / 4.0) * 100.0, 1)

    conn = get_conn()
    try:
        due_rows = conn.execute(
            """SELECT pred_id, predicted_at, horizon_min
               FROM ai_predictions
               WHERE evaluated_at IS NULL AND predicted_at <= ?
               ORDER BY predicted_at ASC LIMIT 500""",
            (due_cutoff,),
        ).fetchall()
        updates = []
        for row in due_rows:
            try:
                pred_dt = datetime.strptime(row["predicted_at"], "%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError):
                continue
            if now_dt >= pred_dt + timedelta(minutes=float(row["horizon_min"])):
                updates.append((occ_pct_now, occ_now, now_str, row["pred_id"]))
        if updates:
            conn.executemany(
                """UPDATE ai_predictions
                   SET actual_occ_pct=?, actual_bays=?, evaluated_at=?
                   WHERE pred_id=? AND evaluated_at IS NULL""",
                updates,
            )
            conn.commit()
    except sqlite3.Error as exc:
        print(f"[AI EVAL WARN] Could not evaluate due predictions: {exc}")
    finally:
        conn.close()

def get_recent_ai_predictions(limit=8):
    conn = get_conn()
    try:
        return conn.execute(
            "SELECT * FROM ai_predictions ORDER BY pred_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()

# ==================== AI PREDICTION (STAGE 2, ADVISORY ONLY) ====================
def get_live_rates_from_db():
    window_min = 3.0 if DEMO_TIME_SCALE else 10.0
    cutoff = (datetime.now() - timedelta(minutes=window_min)).strftime("%Y-%m-%d %H:%M:%S")

    conn = get_conn()
    try:
        arrivals = conn.execute(
            """SELECT COUNT(*) FROM parking_sessions
               WHERE session_status != 'CANCELLED'
                 AND bay_number IS NOT NULL
                 AND entry_time >= ?""",
            (cutoff,),
        ).fetchone()[0]
        departures = conn.execute(
            """SELECT COUNT(*) FROM parking_sessions
               WHERE session_status='COMPLETED' AND exit_time IS NOT NULL AND exit_time >= ?""",
            (cutoff,),
        ).fetchone()[0]
    finally:
        conn.close()
    return round(arrivals / window_min, 3), round(departures / window_min, 3)

def predict_ai_risk(occupied: int, sim_hour, log_pred=True):
    """Stage 2: 30-min Random Forest Regressor (delta) + Random Forest Classifier."""
    if ai_bundle is None:
        if ai_load_status == "LOADING" or ai_load_status == "NOT_STARTED":
            return "AI LOADING", None, None, None, "The 30-minute model is loading in the background.", ""
        return "AI NOT LOADED", None, None, None, "Run train_ai.py to build Stage 2 models.", ""

    rfr = ai_bundle["regressor"]
    rfc = ai_bundle["classifier"]
    horizon_min = int(ai_bundle.get("horizon_minutes", 30))
    threshold = float(ai_bundle.get("full_threshold", 0.80))
    h_min, h_max = ai_bundle.get("hour_bounds", [8.17, 16.07])
    c_min, c_max = ai_bundle.get("change_bounds", [-0.25, 0.25])

    occ_rate_now = occupied / 4.0
    arr_rate, dep_rate = get_live_rates_from_db()
    raw_change_30m = ((arr_rate - dep_rate) / 4.0) * 30.0
    change_30m = float(np.clip(raw_change_30m, c_min, c_max))

    now = datetime.now()
    raw_hour = (now.hour + now.minute / 60.0) if sim_hour is None else float(sim_hour)
    eff_hour = float(np.clip(raw_hour, h_min, h_max))
    hour_clamped = 1 if abs(eff_hour - raw_hour) > 1e-6 else 0
    day = now.weekday()
    is_weekend = int(day >= 5)

    features = np.array([[occ_rate_now, change_30m, eff_hour, day, is_weekend]])
    try:
        pred_delta = float(rfr.predict(features)[0])
        pred_occ_rate = float(np.clip(occ_rate_now + pred_delta, 0.0, 1.0))
        pred_occ_pct = round(pred_occ_rate * 100.0, 1)
        pred_bays = round(pred_occ_rate * 4.0, 2)
        prob_full = round(float(rfc.predict_proba(features)[0, 1]) * 100.0, 1)

        if occupied == 4:
            risk = "FULL NOW"
        elif prob_full >= 70.0 or pred_occ_rate >= 0.85:
            risk = "HIGH RISK"
        elif prob_full >= 30.0 or pred_occ_rate >= 0.65:
            risk = "MEDIUM RISK"
        else:
            risk = "LOW RISK"

        clamp_note = (
            f"Note: hour {raw_hour:.1f} clamped to dataset daytime range {h_min:.1f}-{h_max:.1f}."
            if hour_clamped else ""
        )
        debug_text = (
            f"occ={occupied}/4 ({occ_rate_now*100:.0f}%), d30={change_30m:+.2f}, "
            f"arr={arr_rate}/m, dep={dep_rate}/m, h={eff_hour:.1f}, day={day} "
            f"-> +{horizon_min}m: {pred_bays:.2f}/4 ({pred_occ_pct:.1f}%), "
            f"P(>={int(threshold*100)}%)={prob_full:.1f}% [{risk}]"
        )
        if log_pred:
            log_ai_prediction(
                occupied, change_30m, eff_hour, hour_clamped,
                pred_occ_pct, pred_bays, prob_full, risk, horizon_min,
            )
        return risk, pred_occ_pct, pred_bays, prob_full, debug_text, clamp_note
    except Exception as exc:
        return "AI ERROR", None, None, None, f"Prediction failed: {exc}", ""

# ==================== BLYNK HTTPS SYNC (V0-V13) ====================
def blynk_batch_update(updates: dict):
    if not ENABLE_DIRECT_BLYNK or not BLYNK_TOKEN or BLYNK_TOKEN == "YOUR_BLYNK_AUTH_TOKEN":
        return
    url = f"https://{BLYNK_SERVER}/external/api/batch/update"
    params = {"token": BLYNK_TOKEN, **updates}
    try:
        r = requests.get(url, params=params, timeout=3)
        if r.status_code == 308:
            print(f"[BLYNK] Wrong region! Redirect URL: {r.headers.get('Location')}")
        elif r.status_code != 200:
            print(f"[BLYNK] Update error {r.status_code}: {r.text}")
    except Exception as e:
        print(f"[BLYNK] Network warning: {e}")

_blynk_queue = queue.Queue(maxsize=32)
_blynk_worker_started = False


def _blynk_worker():
    while True:
        payload = _blynk_queue.get()
        try:
            blynk_batch_update(payload)
        except Exception as exc:
            print(f"[BLYNK] Queue worker warning: {exc}")
        finally:
            _blynk_queue.task_done()


def blynk_get_pay_button():
    """Returns 1, 0, or None on network/API failure (never fakes 0 on error)."""
    if not ENABLE_DIRECT_BLYNK or not BLYNK_TOKEN or BLYNK_TOKEN == "YOUR_BLYNK_AUTH_TOKEN":
        return None
    url = f"https://{BLYNK_SERVER}/external/api/get"
    try:
        r = requests.get(url, params={"token": BLYNK_TOKEN, "V11": ""}, timeout=3)
        if r.status_code == 200:
            val = r.text.strip().strip('[]"')
            if val in ("1", "1.0"):
                return 1
            if val in ("0", "0.0"):
                return 0
    except Exception as e:
        print(f"[BLYNK] Poll warning: {e}")
    return None

_sync_cond = threading.Condition()
_sync_pending = False
_sync_pending_log_pred = False
_sync_pending_extra = {}
_sync_submitted_seq = 0
_sync_completed_seq = 0
_sync_worker_started = False


def _perform_sync_once(extra_updates=None, log_pred=False):
    """Build a fresh AI/Blynk snapshot away from Flask and serial hot paths."""
    with lock:
        bays = list(state["bays"])
        sim_hour = state["sim_hour"]

    occupied = bays.count(1)
    risk, pred_occ_pct, pred_bays, full_prob, debug_text, clamp_note = predict_ai_risk(
        occupied, sim_hour, log_pred=log_pred
    )

    payload = None
    with lock:
        # Do not apply a prediction calculated against a stale occupancy snapshot.
        if state["bays"] == bays and state["sim_hour"] == sim_hour:
            state["ai_risk"] = risk
            state["pred_occ_pct"] = pred_occ_pct
            state["pred_bays"] = pred_bays
            state["fullness_prob"] = full_prob
            state["ai_debug"] = debug_text
            state["ai_clamped_note"] = clamp_note

        if USE_SERIAL and not state["hw_synced"]:
            print("[BLYNK] Skipping push until first hardware P:/S: packet arrives.")
            return

        live_bays = list(state["bays"])
        free_slots = live_bays.count(0)
        pe = dict(state["pending_exit"]) if state["pending_exit"] else None
        ea = dict(state["exit_authorized"]) if state["exit_authorized"] else None
        if pe:
            v8_txt, v9_txt, v10_txt = pe["vehicle_id"], pe["duration_str"], f"RM {pe['fee']:.2f}"
        elif ea:
            v8_txt, v9_txt, v10_txt = f"{ea['vehicle_id']} PAID - Exit Open", "PAID", "Exit Open"
        else:
            v8_txt, v9_txt, v10_txt = "No vehicle", "00:00", "RM 0.00"

        cur_risk = state["ai_risk"]
        cur_prob = state["fullness_prob"]
        cur_pred_bays = state["pred_bays"]
        v7_txt = f"{cur_risk} ({cur_prob:.0f}%)" if cur_prob is not None else cur_risk
        payload = {
            "V0": free_slots,
            "V1": live_bays[0], "V2": live_bays[1], "V3": live_bays[2], "V4": live_bays[3],
            "V5": state["gate_in"],
            "V6": state["gate_out"],
            "V7": v7_txt,
            "V8": v8_txt,
            "V9": v9_txt,
            "V10": v10_txt,
        }
        if ENABLE_EXTRA_AI_PINS:
            payload["V12"] = f"{cur_pred_bays:.1f}/4 in 30m" if cur_pred_bays is not None else "N/A"
            payload["V13"] = int(round(cur_prob)) if cur_prob is not None else 0
        if extra_updates:
            payload.update(extra_updates)

    if ENABLE_DIRECT_BLYNK and BLYNK_TOKEN and payload is not None:
        try:
            _blynk_queue.put_nowait(payload)
        except queue.Full:
            # Retain the newest state if the cloud is slower than local updates.
            try:
                _blynk_queue.get_nowait()
                _blynk_queue.task_done()
            except queue.Empty:
                pass
            try:
                _blynk_queue.put_nowait(payload)
            except queue.Full:
                pass


def _ai_sync_worker():
    global _sync_pending, _sync_pending_log_pred, _sync_completed_seq
    while True:
        with _sync_cond:
            while not _sync_pending:
                _sync_cond.wait()
            log_pred = _sync_pending_log_pred
            extra_updates = dict(_sync_pending_extra)
            batch_seq = _sync_submitted_seq
            _sync_pending = False
            _sync_pending_log_pred = False
            _sync_pending_extra.clear()

        try:
            _perform_sync_once(extra_updates=extra_updates or None, log_pred=log_pred)
        except Exception as exc:
            print(f"[SYNC WARN] Background AI/Blynk sync failed: {exc}")
        finally:
            with _sync_cond:
                _sync_completed_seq = max(_sync_completed_seq, batch_seq)
                _sync_cond.notify_all()


def sync_all_to_blynk(extra_updates=None, log_pred=False, wait=False, wait_timeout=2.0):
    """Coalesce state changes; never run model inference or Blynk I/O in a request."""
    global _sync_pending, _sync_pending_log_pred, _sync_submitted_seq
    if not _sync_worker_started:
        # Safe fallback for unit tests or calls made before start_runtime().
        _perform_sync_once(extra_updates=extra_updates, log_pred=log_pred)
        return

    with _sync_cond:
        _sync_pending = True
        _sync_pending_log_pred = _sync_pending_log_pred or bool(log_pred)
        if extra_updates:
            _sync_pending_extra.update(extra_updates)
        _sync_submitted_seq += 1
        target_seq = _sync_submitted_seq
        _sync_cond.notify()

        if wait:
            deadline = time.monotonic() + max(0.0, wait_timeout)
            while _sync_completed_seq < target_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                _sync_cond.wait(timeout=remaining)

# ==================== SERIAL TO ESP32 (THREAD-SAFE) ====================
def send_to_esp32(line: str):
    msg = line.strip()
    if not msg:
        return
    with ser_lock:
        if ser and ser.is_open:
            try:
                ser.write((msg + "\n").encode("utf-8"))
                print(f"[ESP32 TX] {msg}")
            except Exception as e:
                print(f"[SERIAL] Write failed: {e}")
        else:
            print(f"[SIM ESP32 TX] {msg}")

def on_ir1_vehicle_detected():
    print("[HOOK] IR1 detected vehicle -> ready for entrance QR scan.")

def on_ir2_vehicle_detected():
    print("[HOOK] IR2 detected vehicle -> ready for exit QR scan.")

# ==================== PARKING LOGIC (DB-FIRST, LOCK-SERIALIZED) ====================
def parse_optional_int(raw):
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None

def has_open_session(conn, vehicle_id: str) -> bool:
    row = conn.execute(
        """SELECT session_id FROM parking_sessions
           WHERE vehicle_id=? AND session_status IN (?, ?, ?)""",
        (vehicle_id, *OPEN_STATES),
    ).fetchone()
    return row is not None

def record_entry(vehicle_id: str, bay_num: int):
    if not vehicle_id or bay_num not in (1, 2, 3, 4):
        with lock:
            state["last_event"] = "Please enter a valid vehicle ID and bay (1-4)."
        return

    entry_ok = False
    with entry_lock:
        with lock:
            if state["pending_entry"] is not None:
                state["last_event"] = (
                    f"Cannot start a separate simulation entry while {state['pending_entry']['vehicle_id']} "
                    "is waiting for bay assignment. Assign or cancel that pending entry first."
                )
                return
            if state["bays"][bay_num - 1] == 1:
                state["last_event"] = f"Bay {bay_num} is already occupied."
                return

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = get_conn()
        try:
            if has_open_session(conn, vehicle_id):
                with lock:
                    state["last_event"] = f"{vehicle_id} already has an open session."
                return
            cur = conn.execute(
                """INSERT INTO parking_sessions
                   (vehicle_id, bay_number, entry_time, payment_status, session_status)
                   VALUES (?, ?, ?, 'UNPAID', 'ACTIVE')""",
                (vehicle_id, bay_num, now_str),
            )
            sid = cur.lastrowid
            conn.commit()
        except sqlite3.IntegrityError:
            with lock:
                state["last_event"] = f"{vehicle_id} or Bay {bay_num} already has an open session."
            return
        except sqlite3.Error as e:
            with lock:
                state["last_event"] = f"Database error on entry: {e}"
            return
        finally:
            conn.close()

        bay_taken = False
        with lock:
            if state["bays"][bay_num - 1] == 1:
                bay_taken = True
                state["last_event"] = f"Bay {bay_num} became occupied during update."
            else:
                state["bays"][bay_num - 1] = 1
                if not USE_SERIAL:
                    state["gate_in"] = 1
                    state["gate_in_gen"] += 1
                    gate_gen = state["gate_in_gen"]
                else:
                    gate_gen = None
                state["last_event"] = f"{vehicle_id} entered -> Bay {bay_num} (ACTIVE)."
                entry_ok = True

        if bay_taken:
            conn = get_conn()
            try:
                conn.execute("DELETE FROM parking_sessions WHERE session_id=?", (sid,))
                conn.commit()
            finally:
                conn.close()
            return

    if entry_ok:
        send_to_esp32(f"C:IN_OK,{vehicle_id}")
        sync_all_to_blynk()
        if not USE_SERIAL:
            def close_entry_gate(expected_gen=gate_gen):
                time.sleep(3)
                with lock:
                    if state["gate_in_gen"] != expected_gen:
                        return
                    state["gate_in"] = 0
                sync_all_to_blynk(log_pred=False)
            threading.Thread(target=close_entry_gate, daemon=True).start()

def handle_hardware_entry_scan(vehicle_id: str) -> bool:
    if not vehicle_id:
        return False

    authorized = False
    with entry_lock:
        with lock:
            if USE_SERIAL and not state["hw_synced"]:
                state["last_event"] = "Waiting for initial hardware sensor packet before entry."
                return False
            if state["pending_entry"] is not None:
                state["last_event"] = (
                    f"Hold {vehicle_id}: still waiting for {state['pending_entry']['vehicle_id']} to park."
                )
                return False
            bays_snap = list(state["bays"])
            if bays_snap.count(0) <= 0:
                state["last_event"] = f"Parking FULL. Entrance denied for {vehicle_id}."
                return False

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = get_conn()
        try:
            if has_open_session(conn, vehicle_id):
                with lock:
                    state["last_event"] = f"{vehicle_id} already has an open session."
                return False
            cur = conn.execute(
                """INSERT INTO parking_sessions
                   (vehicle_id, bay_number, entry_time, payment_status, session_status)
                   VALUES (?, NULL, ?, 'UNPAID', 'ACTIVE')""",
                (vehicle_id, now_str),
            )
            sid = cur.lastrowid
            conn.commit()
        except sqlite3.IntegrityError:
            with lock:
                state["last_event"] = (
                    f"Entry blocked for {vehicle_id}: duplicate open session or another entry is pending."
                )
            return False
        except sqlite3.Error as e:
            with lock:
                state["last_event"] = f"Database error on hardware entry: {e}"
            return False
        finally:
            conn.close()

        with lock:
            state["pending_entry"] = {
                "session_id": sid,
                "vehicle_id": vehicle_id,
                "baseline_bays": bays_snap,
                "created_ts": time.monotonic(),
                "ambiguous": False,
                "assigning": False,
                "gate_cmd_accepted": not USE_SERIAL,
                "ack_status": "SIM" if not USE_SERIAL else "WAITING_ACK",
            }
            state["last_event"] = (
                f"{vehicle_id} authorized at entrance. Waiting for exactly 1 bay to become occupied."
            )
            authorized = True

    if authorized:
        if not USE_SERIAL:
            with lock:
                state["gate_in"] = 1
                state["gate_in_gen"] += 1
                gate_gen = state["gate_in_gen"]

            def close_sim_entry_gate(expected_gen=gate_gen):
                time.sleep(3)
                with lock:
                    if state["gate_in_gen"] != expected_gen:
                        return
                    state["gate_in"] = 0
                sync_all_to_blynk(log_pred=False)

            threading.Thread(target=close_sim_entry_gate, daemon=True).start()

        send_to_esp32(f"C:IN_OK,{vehicle_id}")
        sync_all_to_blynk()
    return authorized

def assign_bay_to_pending_entry(session_id: int, vehicle_id: str, bay_num: int, source="Sensor") -> bool:
    if bay_num not in (1, 2, 3, 4):
        return False

    assigned = False
    with entry_lock:
        with lock:
            pe = state["pending_entry"]
            if not pe or pe["session_id"] != session_id:
                return False

            if USE_SERIAL:
                if not state["hw_synced"]:
                    state["last_event"] = "Waiting for hardware synchronization."
                    if source == "Bay Sensor":
                        pe["assigning"] = False
                    return False
                if state["bays"][bay_num - 1] != 1:
                    state["last_event"] = (
                        f"Bay {bay_num} is not physically occupied. "
                        "Manual assignment rejected."
                    )
                    if source == "Bay Sensor":
                        pe["assigning"] = False
                    return False
            elif state["bays"][bay_num - 1] == 1:
                state["last_event"] = f"Bay {bay_num} is already occupied."
                return False

        conn = get_conn()
        try:
            cur = conn.execute(
                """UPDATE parking_sessions
                   SET bay_number=?
                   WHERE session_id=? AND session_status='ACTIVE' AND bay_number IS NULL""",
                (bay_num, session_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                with lock:
                    if state["pending_entry"] and state["pending_entry"]["session_id"] == session_id:
                        state["pending_entry"]["assigning"] = False
                    state["last_event"] = f"Bay assignment skipped for {vehicle_id}: session state changed."
                return False
            conn.commit()
        except sqlite3.IntegrityError:
            with lock:
                if state["pending_entry"] and state["pending_entry"]["session_id"] == session_id:
                    state["pending_entry"]["assigning"] = False
                    if source == "Bay Sensor":
                        state["pending_entry"]["ambiguous"] = True
                state["last_event"] = f"Bay {bay_num} is already assigned to another active session. Manual reconciliation is required."
            return False
        except sqlite3.Error as e:
            with lock:
                if state["pending_entry"] and state["pending_entry"]["session_id"] == session_id:
                    state["pending_entry"]["assigning"] = False
                state["last_event"] = f"Database error assigning Bay {bay_num}: {e}"
            return False
        finally:
            conn.close()

        with lock:
            if state["pending_entry"] and state["pending_entry"]["session_id"] == session_id:
                state["pending_entry"] = None
            if not USE_SERIAL:
                state["bays"][bay_num - 1] = 1
            state["last_event"] = f"{vehicle_id} assigned to Bay {bay_num} via {source} (ACTIVE)."
            assigned = True

    if assigned:
        sync_all_to_blynk()
    return assigned

def cancel_pending_entry(source="Flask Manual Cancel", expected_session_id=None) -> bool:
    cancelled = False
    with entry_lock:
        with lock:
            pe = dict(state["pending_entry"]) if state["pending_entry"] else None
        if not pe:
            return False
        if expected_session_id is not None and pe["session_id"] != expected_session_id:
            return False

        cancel_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = get_conn()
        try:
            cur = conn.execute(
                """UPDATE parking_sessions
                   SET session_status='CANCELLED', cancelled_at=?
                   WHERE session_id=? AND session_status='ACTIVE' AND bay_number IS NULL""",
                (cancel_str, pe["session_id"]),
            )
            if cur.rowcount != 1:
                conn.rollback()
                with lock:
                    state["last_event"] = f"Could not cancel {pe['vehicle_id']}: session already updated."
                return False
            conn.commit()
        except sqlite3.Error as e:
            with lock:
                state["last_event"] = f"Database error cancelling pending entry: {e}"
            return False
        finally:
            conn.close()

        with lock:
            if state["pending_entry"] and state["pending_entry"]["session_id"] == pe["session_id"]:
                state["pending_entry"] = None
            state["last_event"] = f"Pending entry {pe['vehicle_id']} cancelled ({source})."
            cancelled = True

    if cancelled:
        sync_all_to_blynk()
    return cancelled

def prepare_exit(vehicle_id: str) -> bool:
    if not vehicle_id:
        with lock:
            state["last_event"] = "Please enter a valid vehicle ID."
        return False

    prepared = False
    duration_str = ""
    fee = 0.0
    with exit_checkout_lock:
        with lock:
            if state["pending_exit"] is not None:
                state["last_event"] = (
                    f"Exit checkout busy with {state['pending_exit']['vehicle_id']} (PAYMENT_PENDING)."
                )
                return False
            if state["exit_authorized"] is not None:
                state["last_event"] = (
                    f"Exit barrier busy with {state['exit_authorized']['vehicle_id']} (EXIT_AUTHORIZED)."
                )
                return False

        conn = get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM parking_sessions WHERE vehicle_id=? AND session_status='ACTIVE'",
                (vehicle_id,),
            ).fetchone()
            if not row:
                with lock:
                    state["last_event"] = f"No ACTIVE session found for {vehicle_id}."
                return False
            if row["bay_number"] is None:
                with lock:
                    state["last_event"] = (
                        f"Cannot start exit for {vehicle_id}: bay not assigned yet."
                    )
                return False

            try:
                entry_dt = datetime.strptime(row["entry_time"], "%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError):
                with lock:
                    state["last_event"] = f"Invalid entry timestamp for {vehicle_id}."
                return False

            billing_dt = datetime.now()
            elapsed_sec = max(1.0, (billing_dt - entry_dt).total_seconds())
            raw_mins = (elapsed_sec / 10.0) * 60.0 if DEMO_TIME_SCALE else (elapsed_sec / 60.0)
            duration_mins = round(raw_mins, 1)
            started_hours = max(1, math.ceil(duration_mins / 60.0))
            fee = started_hours * RATE_PER_HOUR
            hrs = int(duration_mins // 60)
            mins = int(duration_mins % 60)
            duration_str = f"{hrs:02d}:{mins:02d}"
            billing_str = billing_dt.strftime("%Y-%m-%d %H:%M:%S")

            cur = conn.execute(
                """UPDATE parking_sessions
                   SET billing_time=?, duration_minutes=?, parking_fee=?,
                       payment_status='UNPAID', session_status='PAYMENT_PENDING'
                   WHERE session_id=?
                     AND session_status='ACTIVE'
                     AND bay_number IS NOT NULL""",
                (billing_str, duration_mins, fee, row["session_id"]),
            )
            if cur.rowcount != 1:
                conn.rollback()
                with lock:
                    state["last_event"] = f"Exit billing skipped for {vehicle_id}: session already changed."
                return False
            conn.commit()
        except sqlite3.IntegrityError:
            with lock:
                state["last_event"] = "Another vehicle is already in exit checkout."
            return False
        except sqlite3.Error as e:
            with lock:
                state["last_event"] = f"Database error preparing exit: {e}"
            return False
        finally:
            conn.close()

        with lock:
            state["pending_exit"] = {
                "session_id": row["session_id"],
                "vehicle_id": vehicle_id,
                "bay": row["bay_number"],
                "duration_str": duration_str,
                "fee": fee,
            }
            state["last_event"] = (
                f"{vehicle_id} -> PAYMENT_PENDING. Fee: RM {fee:.2f}. "
                "Driver Portal Pay Now is primary; Blynk V11 remains the admin backup."
            )
            prepared = True

    if prepared:
        send_to_esp32(f"LCD:{vehicle_id},{duration_str},RM{fee:.2f}")
        sync_all_to_blynk(extra_updates={"V11": 0})
    return prepared

def complete_payment(source="Flask Admin", expected_session_id=None) -> bool:
    paid = False
    vid = ""
    with exit_checkout_lock:
        with lock:
            if state["payment_in_progress"]:
                return False
            pe = dict(state["pending_exit"]) if state["pending_exit"] else None
            if not pe:
                return False
            if expected_session_id is not None and pe["session_id"] != expected_session_id:
                return False
            state["payment_in_progress"] = True

        try:
            sid, vid, bay = pe["session_id"], pe["vehicle_id"], pe["bay"]
            payment_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            conn = get_conn()
            try:
                cur = conn.execute(
                    """UPDATE parking_sessions
                       SET payment_time=?, payment_status='PAID', session_status='EXIT_AUTHORIZED'
                       WHERE session_id=?
                         AND session_status='PAYMENT_PENDING'
                         AND payment_status='UNPAID'""",
                    (payment_str, sid),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    with lock:
                        state["last_event"] = (
                            f"Payment rejected for {vid}: session is no longer PAYMENT_PENDING/UNPAID."
                        )
                    return False
                conn.commit()
            except sqlite3.Error as e:
                with lock:
                    state["last_event"] = f"Database error confirming payment for {vid}: {e}"
                return False
            finally:
                conn.close()

            with lock:
                if state["pending_exit"] and state["pending_exit"]["session_id"] == sid:
                    state["pending_exit"] = None
                state["exit_authorized"] = {
                    "session_id": sid,
                    "vehicle_id": vid,
                    "bay": bay,
                    "ir2_cleared": False,
                    "gate_cmd_accepted": not USE_SERIAL,
                    "ack_status": "SIM" if not USE_SERIAL else "WAITING_ACK",
                    "missing_bay_warned": False,
                }
                if not USE_SERIAL:
                    state["gate_out"] = 1
                state["last_event"] = (
                    f"{vid} PAID via {source} -> EXIT_AUTHORIZED. "
                    + ("Waiting for exit clearance." if not USE_SERIAL else "Waiting for Nios II ACK.")
                )
                paid = True
        finally:
            with lock:
                state["payment_in_progress"] = False

    if paid:
        send_to_esp32("PAY:OK")
        send_to_esp32(f"C:OUT_OK,{vid}")
        sync_all_to_blynk(extra_updates={"V11": 0})
    return paid

def resend_exit_command(expected_session_id=None) -> bool:
    vid = None
    with lock:
        ea = state["exit_authorized"]
        if not ea:
            return False
        if expected_session_id is not None and ea["session_id"] != expected_session_id:
            return False
        vid = ea["vehicle_id"]
        ea["gate_cmd_accepted"] = not USE_SERIAL
        ea["ack_status"] = "SIM" if not USE_SERIAL else "WAITING_ACK"
        state["last_event"] = f"Resent C:OUT_OK,{vid} to controller."
    send_to_esp32(f"C:OUT_OK,{vid}")
    return True

def finalize_exit(source="Simulation Exit Cleared", expected_session_id=None, force_manual=False) -> bool:
    completed = False
    with exit_checkout_lock:
        with lock:
            if state["exit_in_progress"]:
                return False
            ea = dict(state["exit_authorized"]) if state["exit_authorized"] else None
            if not ea:
                return False
            if expected_session_id is not None and ea["session_id"] != expected_session_id:
                return False
            if not force_manual and ea["bay"] not in (1, 2, 3, 4):
                state["last_event"] = (
                    f"Cannot auto-complete exit for {ea['vehicle_id']}: bay is missing. Complete manually."
                )
                return False
            state["exit_in_progress"] = True

        try:
            sid, vid, bay = ea["session_id"], ea["vehicle_id"], ea["bay"]
            exit_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            conn = get_conn()
            try:
                cur = conn.execute(
                    """UPDATE parking_sessions
                       SET exit_time=?, session_status='COMPLETED'
                       WHERE session_id=?
                         AND session_status='EXIT_AUTHORIZED'
                         AND payment_status='PAID'""",
                    (exit_str, sid),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    with lock:
                        state["last_event"] = (
                            f"Exit completion rejected for {vid}: session not EXIT_AUTHORIZED/PAID."
                        )
                    return False
                conn.commit()
            except sqlite3.Error as e:
                with lock:
                    state["last_event"] = f"Database error completing exit for {vid}: {e}"
                return False
            finally:
                conn.close()

            with lock:
                if state["exit_authorized"] and state["exit_authorized"]["session_id"] == sid:
                    state["exit_authorized"] = None
                if not USE_SERIAL:
                    state["gate_out"] = 0
                    if bay in (1, 2, 3, 4):
                        state["bays"][bay - 1] = 0
                state["last_event"] = f"{vid} exited ({source}) -> COMPLETED."
                completed = True
        finally:
            with lock:
                state["exit_in_progress"] = False

    if completed:
        sync_all_to_blynk()
    return completed

# ==================== FULL SERIAL PACKET & ACK PARSER ====================
def parse_serial_line(raw: str):
    line = raw.strip()
    if not line:
        return

    if line == "PAY:BTN":
        complete_payment(source="Blynk (via ESP32)")
        return

    if line.startswith("ACK:"):
        print(f"[HW ACK] {line}")
        with lock:
            if line in ("ACK:IN_ACCEPTED", "ACK:IN_OPEN"):
                if state["pending_entry"]:
                    state["pending_entry"]["gate_cmd_accepted"] = True
                    state["pending_entry"]["ack_status"] = line
                    state["last_event"] = f"Entrance gate command accepted ({line})."
                else:
                    state["last_event"] = f"Controller message: {line}"
            elif line in ("ACK:OUT_ACCEPTED", "ACK:OUT_OPEN"):
                if state["exit_authorized"]:
                    state["exit_authorized"]["gate_cmd_accepted"] = True
                    state["exit_authorized"]["ack_status"] = line
                    state["last_event"] = f"Exit gate command accepted ({line})."
                else:
                    state["last_event"] = f"Controller message: {line}"
            else:
                state["last_event"] = f"Controller message: {line}"
        return

    if line.startswith("ERR:"):
        print(f"[HW ERR] {line}")
        with lock:
            if state["exit_authorized"] and not state["exit_authorized"]["gate_cmd_accepted"]:
                state["exit_authorized"]["ack_status"] = line
            elif state["pending_entry"] and not state["pending_entry"]["gate_cmd_accepted"]:
                state["pending_entry"]["ack_status"] = line
            state["last_event"] = f"Controller ERROR (NOT accepted): {line}"
        return

    is_p = line.startswith("P:")
    is_s = line.startswith("S:")
    if not (is_p or is_s):
        print(f"[SERIAL RX] {line}")
        return

    parts = [p.strip() for p in line[2:].split(",")]
    free_mismatch = False
    reported_free = None
    try:
        if is_p:
            if len(parts) < 9:
                print(f"[SERIAL] Short P: packet ignored: {line}")
                return
            ir1_raw, ir2_raw = int(parts[0]), int(parts[1])
            new_bays = [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])]
            reported_free = int(parts[6])
            gin, gout = int(parts[7]), int(parts[8])
            if not all(v in (0, 1) for v in (ir1_raw, ir2_raw, *new_bays, gin, gout)) or not (0 <= reported_free <= 4):
                print(f"[SERIAL] Invalid values in P: packet: {line}")
                return
            derived_free = new_bays.count(0)
            if reported_free != derived_free:
                free_mismatch = True
                print(f"[WARN] FREE={reported_free} disagrees with bays={new_bays}; using bay-derived free={derived_free}")
        else:
            if len(parts) < 6:
                print(f"[SERIAL] Short S: packet ignored: {line}")
                return
            ir1_raw, ir2_raw = int(parts[0]), int(parts[1])
            new_bays = [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])]
            gin = gout = None
            if not all(v in (0, 1) for v in (ir1_raw, ir2_raw, *new_bays)):
                print(f"[SERIAL] Invalid values in S: packet: {line}")
                return
    except ValueError:
        print(f"[SERIAL] Non-integer packet ignored: {line}")
        return

    ir1 = 1 if ir1_raw == IR_ACTIVE_LEVEL else 0
    ir2 = 1 if ir2_raw == IR_ACTIVE_LEVEL else 0

    trigger_ir1 = False
    trigger_ir2 = False
    pending_assign = None
    finalize_sid = None
    need_sync = False

    with lock:
        was_synced = state["hw_synced"]
        prev_ir1 = state["prev_ir1"]
        prev_ir2 = state["prev_ir2"]

        ir1_rising = (prev_ir1 == 0 and ir1 == 1)
        ir1_falling = (prev_ir1 == 1 and ir1 == 0)
        ir2_rising = (prev_ir2 == 0 and ir2 == 1)
        ir2_falling = (prev_ir2 == 1 and ir2 == 0)

        state["ir1"] = ir1
        state["ir2"] = ir2
        state["prev_ir1"] = ir1
        state["prev_ir2"] = ir2
        state["hw_synced"] = True
        if not was_synced:
            need_sync = True

        if ir1_rising:
            state["entry_scan_requested"] = True
            state["last_event"] = "IR1 triggered (entrance): scan vehicle QR code."
            trigger_ir1 = True
        elif ir1_falling:
            state["entry_scan_requested"] = False

        if ir2_rising:
            state["exit_scan_requested"] = True
            state["last_event"] = "IR2 triggered (exit): scan vehicle QR code."
            trigger_ir2 = True
        elif ir2_falling:
            state["exit_scan_requested"] = False

        if new_bays != state["bays"]:
            state["bays"] = new_bays
            need_sync = True

        if is_p:
            state["hw_free_mismatch"] = free_mismatch
            state["hw_free_reported"] = reported_free
            if gin != state["gate_in"] or gout != state["gate_out"]:
                state["gate_in"] = gin
                state["gate_out"] = gout
                need_sync = True

        pe = state["pending_entry"]
        if pe is not None and not pe.get("assigning") and not pe.get("ambiguous"):
            newly_occ = [
                i + 1 for i in range(4)
                if pe["baseline_bays"][i] == 0 and new_bays[i] == 1
            ]
            if len(newly_occ) == 1:
                pe["assigning"] = True
                pending_assign = (pe["session_id"], pe["vehicle_id"], newly_occ[0])
            elif len(newly_occ) > 1:
                pe["ambiguous"] = True
                state["last_event"] = (
                    f"WARNING: Multiple bays changed ({newly_occ}) for {pe['vehicle_id']}. Reconcile manually."
                )
            else:
                pe["baseline_bays"] = list(new_bays)

        ea = state["exit_authorized"]
        if ea is not None and not state["exit_in_progress"]:
            if ir2_falling:
                ea["ir2_cleared"] = True
            if ea["ir2_cleared"]:
                bay_num = ea["bay"]
                if bay_num in (1, 2, 3, 4):
                    if new_bays[bay_num - 1] == 0:
                        finalize_sid = ea["session_id"]
                elif not ea.get("missing_bay_warned"):
                    ea["missing_bay_warned"] = True
                    state["last_event"] = (
                        f"WARNING: {ea['vehicle_id']} cleared IR2 but has no assigned bay. Complete manually."
                    )

    if trigger_ir1:
        on_ir1_vehicle_detected()
    if trigger_ir2:
        on_ir2_vehicle_detected()
    did_assign = False
    if pending_assign is not None:
        did_assign = assign_bay_to_pending_entry(*pending_assign, source="Bay Sensor")
    did_finalize = False
    if finalize_sid is not None:
        did_finalize = finalize_exit(source="Hardware Exit Sensor", expected_session_id=finalize_sid)
    if need_sync and not did_assign and not did_finalize:
        sync_all_to_blynk()

# ==================== BACKGROUND THREADS ====================
def ai_forecast_loop():
    """Refresh/log one advisory forecast every 15 seconds and evaluate due rows."""
    last_eval = 0.0
    while True:
        try:
            if ai_bundle is not None:
                with lock:
                    occupied = state["bays"].count(1)
                    sim_hour = state["sim_hour"]
                risk, pred_pct, pred_bays, full_prob, debug_text, clamp_note = predict_ai_risk(
                    occupied, sim_hour, log_pred=True
                )
                with lock:
                    state["ai_risk"] = risk
                    state["pred_occ_pct"] = pred_pct
                    state["pred_bays"] = pred_bays
                    state["fullness_prob"] = full_prob
                    state["ai_debug"] = debug_text
                    state["ai_clamped_note"] = clamp_note

            now_mono = time.monotonic()
            if now_mono - last_eval >= AI_EVALUATION_INTERVAL_SEC:
                evaluate_due_predictions()
                last_eval = now_mono
        except Exception as exc:
            print(f"[AI LOOP WARN] {exc}")
        time.sleep(AI_FORECAST_INTERVAL_SEC)


def blynk_poll_loop():
    armed_sid = None
    prev_v11 = None
    v11_armed = False
    stale_warned = False

    while True:
        if ENABLE_DIRECT_BLYNK:
            with lock:
                pe = state["pending_exit"]
                waiting_sid = pe["session_id"] if pe else None

            if waiting_sid is None or waiting_sid != armed_sid:
                armed_sid = waiting_sid
                prev_v11 = None
                v11_armed = False
                stale_warned = False

            if waiting_sid is not None:
                val = blynk_get_pay_button()
                if val is not None:
                    if not v11_armed:
                        if val == 0:
                            v11_armed = True
                            prev_v11 = 0
                        elif not stale_warned:
                            stale_warned = True
                            print("[BLYNK WARN] V11 is stuck at 1; waiting for 0 before arming payment.")
                    else:
                        if prev_v11 == 0 and val == 1:
                            complete_payment(source="Blynk App", expected_session_id=waiting_sid)
                        prev_v11 = val

        time.sleep(BLYNK_POLL_INTERVAL)

def serial_read_loop():
    while True:
        if ser and ser.is_open:
            try:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if raw:
                    parse_serial_line(raw)
            except Exception as e:
                print(f"[SERIAL] Read warning: {e}")
        time.sleep(0.05)

# ==================== FLASK ADMIN DASHBOARD ====================
LAMBO_SVG_HTML = r"""<svg class="car-svg svj-svg" viewBox="0 0 100 200" role="img" aria-label="Orange Lamborghini SVJ-style sports car illustration">
  <ellipse cx="50" cy="103" rx="35" ry="89" fill="#000" opacity=".30"/>
  <!-- tyres -->
  <g fill="#05070b" stroke="#64748b" stroke-width="1.2">
    <path d="M7 43 Q5 36 10 32 L17 30 Q21 31 21 39 L20 57 Q19 63 12 62 L8 58 Z"/>
    <path d="M93 43 Q95 36 90 32 L83 30 Q79 31 79 39 L80 57 Q81 63 88 62 L92 58 Z"/>
    <path d="M8 133 Q6 126 11 123 L18 123 Q22 126 21 135 L20 151 Q19 157 12 156 L8 151 Z"/>
    <path d="M92 133 Q94 126 89 123 L82 123 Q78 126 79 135 L80 151 Q81 157 88 156 L92 151 Z"/>
  </g>
  <g stroke="#94a3b8" stroke-width="1" opacity=".65" fill="none">
    <path d="M11 39 L17 37 M10 48 L18 46 M11 55 L18 53 M89 39 L83 37 M90 48 L82 46 M89 55 L82 53"/>
    <path d="M11 131 L18 130 M11 143 L18 142 M89 131 L82 130 M89 143 L82 142"/>
  </g>
  <!-- rear diffuser and wing -->
  <path d="M23 184 L77 184 L84 194 L16 194 Z" fill="#1b2431" stroke="#f97316" stroke-width="2"/>
  <path d="M17 188 L83 188 M27 185 L23 194 M39 185 L37 194 M50 185 L50 194 M61 185 L63 194 M73 185 L77 194" stroke="#94a3b8" stroke-width="1.4" opacity=".7"/>
  <path d="M13 178 L87 178 L91 184 L9 184 Z" fill="#111827" stroke="#f97316" stroke-width="1.5"/>
  <path d="M19 174 L81 174 L86 181 L14 181 Z" fill="#272f3d" stroke="#64748b" stroke-width="1"/>
  <!-- main angular body -->
  <path d="M50 5 C42 5 35 11 31 19 L23 35 L18 62 L16 91 L17 139 L22 166 L30 181 L70 181 L78 166 L83 139 L84 91 L82 62 L77 35 L69 19 C65 11 58 5 50 5 Z" fill="#f97316" stroke="#ffbf73" stroke-width="1.5"/>
  <path d="M50 9 L37 19 L29 40 L25 65 L24 93 L25 143 L31 169 L40 178 L60 178 L69 169 L75 143 L76 93 L75 65 L71 40 L63 19 Z" fill="none" stroke="#7c2d12" stroke-width="1.4" opacity=".8"/>
  <!-- front splitter / nose -->
  <path d="M25 28 L34 14 L50 8 L66 14 L75 28 L66 33 L50 27 L34 33 Z" fill="#171e29" stroke="#f8a24a" stroke-width="1.2"/>
  <path d="M29 27 L41 17 L50 14 L59 17 L71 27 L63 29 L50 24 L37 29 Z" fill="#0b111b"/>
  <path d="M26 29 L43 24 L39 34 L25 39 Z M74 29 L57 24 L61 34 L75 39 Z" fill="#fef3c7" stroke="#fff7ed" stroke-width=".8"/>
  <path d="M27 34 L38 31 L34 37 L25 42 Z M73 34 L62 31 L66 37 L75 42 Z" fill="#fff" opacity=".85"/>
  <path d="M22 47 L31 42 L28 58 L19 62 Z M78 47 L69 42 L72 58 L81 62 Z" fill="#111827" stroke="#fdba74" stroke-width="1"/>
  <!-- front windshield -->
  <path d="M33 36 L67 36 L72 63 L66 77 L34 77 L28 63 Z" fill="#243b52" stroke="#fcd4a5" stroke-width="1.4"/>
  <path d="M50 38 L50 75" stroke="#94a3b8" stroke-width="1" opacity=".5"/>
  <path d="M33 42 L44 39 L39 69 L31 62 Z M67 42 L56 39 L61 69 L69 62 Z" fill="#dbeafe" opacity=".12"/>
  <!-- roof and side intakes -->
  <path d="M30 78 L70 78 L68 119 L63 133 L37 133 L32 119 Z" fill="#111827" stroke="#fb923c" stroke-width="1.5"/>
  <path d="M35 83 L65 83 L64 116 L59 126 L41 126 L36 116 Z" fill="#243b52" stroke="#64748b" stroke-width="1"/>
  <path d="M50 84 L50 125" stroke="#cbd5e1" stroke-width="1" opacity=".3"/>
  <path d="M22 79 L31 75 L29 119 L21 128 L18 111 Z M78 79 L69 75 L71 119 L79 128 L82 111 Z" fill="#202938" stroke="#fb923c" stroke-width="1"/>
  <path d="M22 88 L29 84 M21 96 L29 92 M21 104 L28 100 M78 88 L71 84 M79 96 L71 92 M79 104 L72 100" stroke="#fbbf24" stroke-width="1" opacity=".65"/>
  <!-- rear engine cover vents -->
  <path d="M31 137 L69 137 L74 165 L65 175 L35 175 L26 165 Z" fill="#171e29" stroke="#fb923c" stroke-width="1.2"/>
  <path d="M35 143 L65 143 M33 149 L67 149 M31 155 L69 155 M31 161 L69 161" stroke="#64748b" stroke-width="2" stroke-linecap="round"/>
  <path d="M35 165 L65 165" stroke="#f97316" stroke-width="2"/>
  <!-- rear lights -->
  <path d="M19 169 L34 173 L32 179 L17 175 Z M81 169 L66 173 L68 179 L83 175 Z" fill="#ef4444" stroke="#fecaca" stroke-width=".8"/>
  <path d="M20 171 L31 175 M80 171 L69 175" stroke="#fee2e2" stroke-width="1.2"/>
  <!-- details -->
  <path d="M16 63 L22 66 L20 72 L15 70 Z M84 63 L78 66 L80 72 L85 70 Z" fill="#f8fafc" opacity=".75"/>
  <path d="M42 131 L58 131" stroke="#f8fafc" stroke-width="1" opacity=".28"/>
  <text x="50" y="158" text-anchor="middle" fill="#cbd5e1" font-size="5" font-family="Arial,sans-serif" font-weight="700" letter-spacing="1">SVJ</text>
</svg>"""

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="theme-patch" content="stage8-road-following-svj-animation">
  <title>Smart Parking Admin | Command Deck</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root{
      --bg:#090b0f;--card:#131822;--border:rgba(255,255,255,0.09);
      --gold:#f5b800;--gold-hi:#ffd23f;--gold-dim:rgba(245,184,0,0.14);--gold-bd:rgba(245,184,0,0.42);
      --text:#f4f7fb;--muted:#94a3b8;
      --green:#22c55e;--green-bg:rgba(34,197,94,0.14);--green-bd:rgba(34,197,94,0.45);
      --red:#ef4444;--red-bg:rgba(239,68,68,0.14);--red-bd:rgba(239,68,68,0.48);
      --amber:#f59e0b;--amber-bg:rgba(245,158,11,0.15);--amber-bd:rgba(245,158,11,0.48);
      --purple-bd:rgba(168,85,247,0.48);
      --fd:"Barlow Condensed","Barlow","Segoe UI",Arial,sans-serif;
      --fb:"Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
      --fm:"JetBrains Mono","Cascadia Mono",Consolas,monospace;
    }
    *{box-sizing:border-box;}
    html,body{max-width:100%;overflow-x:hidden;}
    body{
      margin:0;min-height:100vh;font-family:var(--fb);color:var(--text);line-height:1.45;
      background-color:var(--bg);
      background-image:
        radial-gradient(ellipse 85% 42% at 50% -10%,rgba(245,184,0,0.14),transparent 65%),
        radial-gradient(ellipse 50% 36% at 94% 16%,rgba(59,130,246,0.08),transparent 60%),
        linear-gradient(rgba(255,255,255,0.024) 1px,transparent 1px),
        linear-gradient(90deg,rgba(255,255,255,0.024) 1px,transparent 1px);
      background-size:100% 100%,100% 100%,44px 44px,44px 44px;
      background-attachment:fixed;
    }
    @keyframes fadeUp{from{opacity:0;transform:translateY(12px);}to{opacity:1;transform:translateY(0);} }
    @keyframes pulseRing{0%{transform:scale(.85);opacity:.9;}75%{transform:scale(2.2);opacity:0;}100%{transform:scale(2.2);opacity:0;} }
    @keyframes beamSweep{0%{transform:translateX(-140%) skewX(-22deg);}100%{transform:translateX(240%) skewX(-22deg);} }
    @keyframes parkIn{from{opacity:0;transform:translateY(22px) scale(.92);}to{opacity:1;transform:translateY(0) scale(1);} }
    @keyframes subtleFloat{0%,100%{transform:translateY(0);}50%{transform:translateY(-2px);} }
    @keyframes valuePop{0%{color:var(--gold-hi);text-shadow:0 0 12px rgba(245,184,0,.55);}100%{color:var(--text);text-shadow:none;} }
    @keyframes alertPulse{0%,100%{box-shadow:0 0 0 0 rgba(245,184,0,.22);}50%{box-shadow:0 0 18px 0 rgba(245,184,0,.38);} }
    .anim-in{opacity:0;animation:fadeUp .48s cubic-bezier(.22,1,.36,1) forwards;}
    .d1{animation-delay:.04s;}.d2{animation-delay:.10s;}.d3{animation-delay:.16s;}.d4{animation-delay:.22s;}.d5{animation-delay:.28s;}
    .topbar{position:sticky;top:0;z-index:40;padding:12px 16px;background:rgba(10,12,16,.84);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-bottom:1px solid rgba(255,255,255,.08);}
    .topbar::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:1px;background:linear-gradient(90deg,transparent,rgba(245,184,0,.65),transparent);}
    .topbar-inner{max-width:1260px;margin:0 auto;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;}
    .brand{display:flex;align-items:center;gap:11px;}
    .logo-mark{width:38px;height:38px;border-radius:9px;flex:0 0 auto;background:linear-gradient(145deg,#ffd23f,#f5b800 55%,#d49b00);color:#0a0c10;font-family:var(--fd);font-weight:800;font-size:24px;line-height:1;display:flex;align-items:center;justify-content:center;box-shadow:0 0 0 1px rgba(255,255,255,.25) inset,0 4px 16px rgba(245,184,0,.28);}
    .brand h1{margin:0;font-family:var(--fd);font-size:22px;font-weight:800;letter-spacing:1.1px;text-transform:uppercase;line-height:1.05;}
    .brand-sub{font-size:11px;font-weight:600;color:var(--gold);letter-spacing:1.1px;text-transform:uppercase;margin-top:1px;}
    .top-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
    .top-actions form{margin:0;}
    .btn-nav,.btn-logout{display:inline-flex;align-items:center;padding:8px 14px;border-radius:9px;font-family:var(--fb);font-size:13px;font-weight:700;letter-spacing:.3px;text-decoration:none;cursor:pointer;white-space:nowrap;transition:transform .16s ease,background .18s ease,border-color .18s ease,color .18s ease;}
    .btn-nav{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.16);color:#e2e8f0;}
    .btn-nav:hover{background:rgba(255,255,255,.12);border-color:var(--gold-bd);color:var(--gold-hi);transform:translateY(-1px);}
    .btn-logout{background:var(--gold);border:1px solid var(--gold);color:#0a0c10;box-shadow:0 2px 12px rgba(245,184,0,.24);}
    .btn-logout:hover{background:var(--gold-hi);transform:translateY(-1px);}
    .wrap{max-width:1260px;margin:18px auto 38px;padding:0 14px;}
    .status-strip,.card{position:relative;overflow:hidden;background:linear-gradient(180deg,rgba(23,29,40,.95),rgba(15,19,27,.97));border:1px solid var(--border);border-radius:16px;padding:16px 18px;margin-bottom:15px;box-shadow:0 14px 36px rgba(0,0,0,.42),0 1px 0 rgba(255,255,255,.05) inset;transition:border-color .2s ease;}
    .card:hover{border-color:rgba(255,255,255,.15);}
    .status-strip{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:12px 16px;}
    .status-strip::before{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(110deg,transparent 25%,rgba(245,184,0,.05) 48%,transparent 65%);animation:beamSweep 12s ease-in-out infinite;}
    .status-msg{position:relative;z-index:1;font-size:13.5px;flex:1 1 260px;color:#dbe4f2;}
    .status-msg b{color:var(--gold);text-transform:uppercase;font-size:11.5px;letter-spacing:.9px;margin-right:4px;}
    .pill-row{position:relative;z-index:1;display:flex;gap:7px;flex-wrap:wrap;align-items:center;}
    .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:11.5px;font-weight:700;letter-spacing:.45px;text-transform:uppercase;white-space:nowrap;background:rgba(255,255,255,.07);color:#dce4f0;border:1px solid rgba(255,255,255,.12);}
    .pill-dot{position:relative;width:7px;height:7px;border-radius:50%;background:currentColor;flex:0 0 auto;}
    .pill-live,.pill-risk-low{background:var(--green-bg);color:#4ade80;border-color:var(--green-bd);}
    .pill-live .pill-dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:currentColor;animation:pulseRing 1.9s cubic-bezier(.2,.8,.3,1) infinite;}
    .pill-err,.pill-risk-high{background:var(--red-bg);color:#f87171;border-color:var(--red-bd);}
    .pill-risk-med{background:var(--amber-bg);color:#fbbf24;border-color:var(--amber-bd);}
    .pill-gold{background:var(--gold-dim);color:var(--gold-hi);border-color:var(--gold-bd);}
    .card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,.07);}
    .card h3{margin:0;font-family:var(--fd);font-size:19px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;color:#fff;display:flex;align-items:center;gap:8px;}
    .card h3::before{content:"";width:4px;height:16px;border-radius:2px;background:var(--gold);box-shadow:0 0 10px rgba(245,184,0,.45);}
    .card-meta{font-family:var(--fm);font-size:12px;color:var(--gold);font-weight:700;}
    .hazard-line{height:3px;width:100%;border-radius:2px;margin:14px 0 0;opacity:.6;background:repeating-linear-gradient(-45deg,#f5b800,#f5b800 8px,#0a0c10 8px,#0a0c10 16px);}
    .warn{background:var(--amber-bg);border-color:var(--amber-bd);color:#fde68a;font-size:13px;}
    .alert-green{background:linear-gradient(135deg,rgba(20,54,34,.92),rgba(13,20,27,.96));border-color:var(--green-bd);}
    .alert-red{background:linear-gradient(135deg,rgba(62,20,24,.94),rgba(16,18,26,.97));border-color:var(--red-bd);animation:alertPulse 2.4s ease-in-out infinite;}
    .alert-amber{background:linear-gradient(135deg,rgba(62,40,12,.92),rgba(15,19,27,.97));border-color:var(--amber-bd);animation:alertPulse 2.6s ease-in-out infinite;}
    .alert-purple{background:linear-gradient(135deg,rgba(46,20,66,.92),rgba(15,19,27,.97));border-color:var(--purple-bd);}
    .hidden{display:none!important;}
    .bays-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:14px;}
    .bay{position:relative;overflow:hidden;padding:14px 10px 12px;min-height:166px;display:flex;flex-direction:column;align-items:center;justify-content:space-between;text-align:center;border-radius:12px;background:linear-gradient(180deg,#151a24,#0e1218);border:1px solid rgba(255,255,255,.12);transition:transform .22s cubic-bezier(.22,1,.36,1),border-color .24s ease,box-shadow .24s ease;}
    .bay:hover{transform:translateY(-3px);}
    .bay::before{content:"";position:absolute;inset:9px 8px 7px;border-left:2px dashed rgba(255,255,255,.15);border-right:2px dashed rgba(255,255,255,.15);border-top:2px solid rgba(255,255,255,.15);border-radius:6px 6px 0 0;pointer-events:none;}
    .bay-led{position:relative;z-index:2;width:50%;height:4px;border-radius:999px;transition:background .3s ease,box-shadow .3s ease;}
    .bay.free{border-color:var(--green-bd);box-shadow:0 8px 22px rgba(0,0,0,.38),0 0 0 1px rgba(34,197,94,.08) inset;}
    .bay.free .bay-led{background:#22c55e;box-shadow:0 0 12px #22c55e,0 0 24px rgba(34,197,94,.45);}
    .bay.free:hover{box-shadow:0 14px 28px rgba(0,0,0,.46),0 0 22px rgba(34,197,94,.18);}
    .bay.occ{border-color:var(--red-bd);box-shadow:0 8px 22px rgba(0,0,0,.42),0 0 0 1px rgba(239,68,68,.10) inset;}
    .bay.occ .bay-led{background:#ef4444;box-shadow:0 0 12px #ef4444,0 0 24px rgba(239,68,68,.45);}
    .bay-label{position:relative;z-index:2;font-family:var(--fm);font-size:11.5px;font-weight:700;letter-spacing:1.3px;color:var(--muted);}
    .bay-slot{position:relative;z-index:2;height:78px;display:flex;align-items:center;justify-content:center;width:100%;}
    .car-svg{width:48px;height:76px;animation:parkIn .46s cubic-bezier(.22,1,.36,1) forwards;filter:drop-shadow(0 7px 9px rgba(0,0,0,.62));}
    .open-p{width:44px;height:44px;border-radius:11px;border:1.5px dashed rgba(34,197,94,.55);background:rgba(34,197,94,.09);color:#4ade80;font-family:var(--fd);font-size:26px;font-weight:800;display:flex;align-items:center;justify-content:center;animation:subtleFloat 2.8s ease-in-out infinite;}
    .bay-state{position:relative;z-index:2;font-family:var(--fd);font-size:15px;font-weight:800;letter-spacing:1px;padding:2px 11px;border-radius:999px;}
    .bay.free .bay-state{color:#4ade80;background:var(--green-bg);}
    .bay.occ .bay-state{color:#f87171;background:var(--red-bg);}
    .sensors-row{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:14px;align-items:center;}
    .sensor-chip{display:inline-flex;align-items:center;gap:8px;font-size:12.5px;padding:6px 12px;border-radius:10px;background:#0c1017;border:1px solid rgba(255,255,255,.12);color:#cbd5e1;transition:background .25s ease,border-color .25s ease,color .25s ease,box-shadow .25s ease;}
    .sensor-chip b{font-family:var(--fm);font-size:11.5px;letter-spacing:.4px;color:#f1f5f9;}
    .sensor-chip.active{background:var(--amber-bg);border-color:var(--amber-bd);color:#fde68a;box-shadow:0 0 14px rgba(245,158,11,.18);}
    .sensor-chip.active b{color:#fbbf24;}
    .sensor-chip.scan-req{background:var(--gold-dim);border-color:var(--gold-bd);color:var(--gold-hi);animation:alertPulse 1.8s ease-in-out infinite;}
    .gate-ico{position:relative;width:24px;height:16px;flex:0 0 auto;}
    .gate-post{position:absolute;left:1px;bottom:2px;width:4px;height:10px;background:#64748b;border-radius:1px;}
    .gate-arm{position:absolute;left:4px;bottom:9px;width:19px;height:3px;border-radius:2px;transform-origin:1px 50%;background:repeating-linear-gradient(90deg,#f5b800,#f5b800 4px,#111 4px,#111 7px);transition:transform .42s cubic-bezier(.22,1,.36,1),filter .3s ease;}
    .sensor-chip.active .gate-arm{transform:rotate(-58deg);filter:drop-shadow(0 0 5px rgba(245,184,0,.7));}
    .ir-dot{position:relative;width:9px;height:9px;border-radius:50%;background:#334155;border:1px solid #64748b;flex:0 0 auto;transition:background .25s ease,border-color .25s ease;}
    .sensor-chip.active .ir-dot{background:#f59e0b;border-color:#fde68a;box-shadow:0 0 10px rgba(245,158,11,.85);}
    .sensor-chip.active .ir-dot::after{content:"";position:absolute;inset:-1px;border-radius:50%;background:#f59e0b;animation:pulseRing 1.4s ease-out infinite;}
    .ai-deck{display:grid;grid-template-columns:188px 1fr;gap:14px;align-items:stretch;}
    .gauge-box{position:relative;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:10px 10px 8px;border-radius:12px;background:#0b0e14;border:1px solid rgba(255,255,255,.08);}
    .gauge-svg{width:162px;height:98px;overflow:visible;}
    .gauge-track{fill:none;stroke:rgba(255,255,255,.10);stroke-width:12;stroke-linecap:round;}
    .gauge-arc{fill:none;stroke:#22c55e;stroke-width:12;stroke-linecap:round;stroke-dasharray:251.33;stroke-dashoffset:251.33;transition:stroke-dashoffset .8s cubic-bezier(.22,1,.36,1),stroke .35s ease;}
    .gauge-readout{position:absolute;bottom:16px;left:0;right:0;text-align:center;}
    .gauge-pct{font-family:var(--fd);font-size:27px;font-weight:800;line-height:1;color:#fff;}
    .gauge-cap{font-size:10px;letter-spacing:.9px;text-transform:uppercase;color:var(--muted);margin-top:2px;font-weight:700;}
    .ai-box{font-family:var(--fm);font-size:12px;line-height:1.55;color:#dbe4f2;background:#0b0e14;padding:12px 14px;border-radius:12px;border:1px solid rgba(255,255,255,.08);overflow-x:auto;white-space:pre-wrap;word-break:break-word;display:flex;flex-direction:column;justify-content:center;}
    .ai-box b{color:var(--gold-hi);}
    .ai-clamped{color:#fb923c;font-weight:700;margin-top:4px;}
    .form-row,.sim-grid,.action-forms{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:12px;}
    .sim-grid{margin-top:0;gap:12px;}
    .sim-grid form{display:flex;align-items:center;gap:9px;flex-wrap:wrap;background:#0b0f16;border:1px solid rgba(255,255,255,.09);padding:12px 14px;border-radius:12px;margin:0;}
    .action-forms form{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:0;}
    .action-text{margin:6px 0 0;font-size:13.5px;color:#e2e8f0;}
    label{font-size:11.5px;color:var(--gold);font-weight:700;letter-spacing:.7px;text-transform:uppercase;}
    .checkbox-label{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:#f1f5f9;font-weight:500;text-transform:none;letter-spacing:0;}
    input[type="text"],input:not([type]),select{padding:8px 11px;border:1px solid rgba(255,255,255,.16);border-radius:9px;font-family:var(--fb);font-size:13.5px;background:#080a0f;color:#fff;min-height:38px;transition:border-color .18s ease,box-shadow .18s ease;}
    select option{background:#121720;color:#fff;}
    input[type="text"]:focus,input:not([type]):focus,select:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(245,184,0,.20);}
    input[name="vehicle_id"]{width:112px;font-family:var(--fm);letter-spacing:.5px;}
    .btn{position:relative;overflow:hidden;padding:9px 15px;border:0;border-radius:9px;background:linear-gradient(135deg,#ffd23f,#f5b800 58%,#de9f00);color:#0a0c10;font-family:var(--fb);font-size:13px;font-weight:700;letter-spacing:.25px;cursor:pointer;min-height:38px;white-space:nowrap;box-shadow:0 4px 14px rgba(245,184,0,.22),0 1px 0 rgba(255,255,255,.4) inset;transition:transform .15s ease,box-shadow .2s ease,filter .2s ease;}
    .btn::after{content:"";position:absolute;top:0;bottom:0;left:0;width:45%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.45),transparent);transform:translateX(-160%) skewX(-22deg);}
    .btn:hover{transform:translateY(-1px);box-shadow:0 8px 20px rgba(245,184,0,.32);filter:brightness(1.05);}
    .btn:hover::after{animation:beamSweep .7s ease;}
    .btn:active{transform:translateY(0) scale(.98);}
    .btn-secondary{background:rgba(255,255,255,.08);color:#f1f5f9;border:1px solid rgba(255,255,255,.18);box-shadow:none;}
    .btn-secondary::after{display:none;}
    .btn-secondary:hover{background:rgba(255,255,255,.15);border-color:var(--gold-bd);color:var(--gold-hi);box-shadow:none;}
    .btn-danger{background:linear-gradient(135deg,#f87171,#dc2626);color:#fff;box-shadow:0 4px 14px rgba(239,68,68,.26);}
    .btn-success{background:linear-gradient(135deg,#34d399,#16a34a);color:#04150a;box-shadow:0 4px 14px rgba(34,197,94,.24);}
    .btn-amber{background:linear-gradient(135deg,#fbbf24,#d97706);color:#0b0d11;box-shadow:0 4px 14px rgba(245,158,11,.24);}
    .badge{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:800;letter-spacing:.4px;color:#fff;white-space:nowrap;}
    .st-ACTIVE{background:#1d4ed8;box-shadow:0 0 10px rgba(59,130,246,.35);}
    .st-PAYMENT_PENDING{background:#d97706;box-shadow:0 0 10px rgba(245,158,11,.35);}
    .st-EXIT_AUTHORIZED{background:#7e22ce;}
    .st-COMPLETED{background:#15803d;}
    .st-CANCELLED{background:#475569;}
    .table-wrap{width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid rgba(255,255,255,.10);border-radius:12px;background:#0c1017;}
    table{width:100%;min-width:780px;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;}
    table.ai-table{min-width:680px;}
    th,td{padding:8px 9px;border-bottom:1px solid rgba(255,255,255,.06);text-align:left;white-space:nowrap;color:#dbe4f2;}
    th{background:#161d29;color:var(--gold);font-family:var(--fd);font-size:13.5px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;}
    tbody tr:nth-child(even){background:rgba(255,255,255,.015);}
    tbody tr:hover{background:rgba(245,184,0,.06);}
    tr:last-child td{border-bottom:0;}
    .live-dur{color:var(--gold-hi);font-family:var(--fm);font-weight:700;}
    .footnote{font-size:11.5px;color:var(--muted);margin:9px 0 0;}
    .val-flash{animation:valuePop .6s ease;}
    @media(max-width:760px){.ai-deck{grid-template-columns:1fr;} .gauge-box{max-width:260px;width:100%;margin:0 auto;} }
    @media(max-width:640px){.bays-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;} .bay{min-height:152px;} .wrap{padding:0 10px;margin-top:12px;} .card{padding:14px;} .brand h1{font-size:18px;} .sim-grid form,.action-forms form{width:100%;} }
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;} }
  </style>
  <style id="stage5c-deck-polish">
    @keyframes laneScroll{from{background-position:0 0;}to{background-position:0 36px;} }
    @keyframes radarSweep{0%{transform:translateY(-36px);opacity:0;}14%{opacity:.7;}86%{opacity:.7;}100%{transform:translateY(250px);opacity:0;} }
    @keyframes brakeGlow{0%,100%{opacity:.75;filter:drop-shadow(0 0 3px #ef4444);}50%{opacity:1;filter:drop-shadow(0 0 9px #ef4444) drop-shadow(0 0 14px #ef4444);} }
    @keyframes headPulse{0%,100%{opacity:.22;}50%{opacity:.48;} }
    @keyframes parkDriveIn{0%{opacity:0;transform:translateY(48px) scale(.88);}62%{opacity:1;transform:translateY(-3px) scale(1.01);}100%{opacity:1;transform:translateY(0) scale(1);} }
    @keyframes entryWait{0%{transform:translateY(40px);opacity:0;}100%{transform:translateY(0);opacity:1;} }
    @keyframes entryPass{0%{transform:translateY(6px);opacity:1;}100%{transform:translateY(-72px);opacity:0;} }
    @keyframes exitArrive{0%{transform:translateY(46px);opacity:0;}100%{transform:translateY(0);opacity:1;} }
    @keyframes exitLeave{0%{transform:translateY(0);opacity:1;}100%{transform:translateY(-78px);opacity:0;} }
    @keyframes wavePing{0%{opacity:.55;transform:scale(.76);}100%{opacity:0;transform:scale(1.28);} }
    @keyframes chevronFlow{0%{opacity:.2;transform:translateX(-3px);}50%{opacity:.95;transform:translateX(2px);}100%{opacity:.2;transform:translateX(-3px);} }
    @keyframes payBlink{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.24);}50%{box-shadow:0 0 18px 0 rgba(239,68,68,.42);} }
    .exit-seq{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:12px;}
    .seq-step{position:relative;padding:7px 9px;border-radius:10px;border:1px solid rgba(255,255,255,.09);background:#0a0e15;font-family:var(--fm);font-size:10px;letter-spacing:.35px;color:var(--muted);text-align:center;transition:all .25s ease;}
    .seq-step b{display:block;font-family:var(--fd);font-size:13px;letter-spacing:.75px;text-transform:uppercase;color:#cbd5e1;margin-bottom:1px;}
    .seq-step.is-active{background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.55);color:#fde68a;box-shadow:0 0 14px rgba(245,158,11,.16);}
    .seq-step.is-active b{color:#fbbf24;}
    .seq-step.is-pay{background:rgba(239,68,68,.16);border-color:rgba(239,68,68,.62);color:#fecaca;animation:payBlink 1.7s ease-in-out infinite;}
    .seq-step.is-pay b{color:#f87171;}
    .seq-step.is-done{background:rgba(34,197,94,.14);border-color:rgba(34,197,94,.52);color:#bbf7d0;}
    .seq-step.is-done b{color:#4ade80;}
    .traffic-deck{display:grid;grid-template-columns:148px minmax(0,1fr) 176px;gap:12px;align-items:stretch;margin-bottom:14px;}
    .lane-panel{position:relative;overflow:hidden;border-radius:13px;border:1px solid rgba(255,255,255,.11);background:linear-gradient(180deg,#121722 0%,#090d14 100%);padding:10px 9px;display:flex;flex-direction:column;justify-content:space-between;min-height:224px;}
    .lane-panel::before{content:"";position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;pointer-events:none;background:repeating-linear-gradient(180deg,rgba(245,184,0,.28) 0 12px,transparent 12px 36px);animation:laneScroll 2s linear infinite;opacity:.48;}
    .lane-panel.is-stopped::before,.lane-panel.is-idle::before{animation-play-state:paused;opacity:.22;}
    .lane-head{position:relative;z-index:2;display:flex;justify-content:space-between;align-items:center;gap:4px;font-family:var(--fm);font-size:10px;font-weight:700;letter-spacing:.7px;color:#cbd5e1;text-transform:uppercase;}
    .lane-badge{padding:2px 7px;border-radius:999px;font-size:9px;border:1px solid rgba(255,255,255,.15);background:#0a0d13;color:#94a3b8;white-space:nowrap;}
    .lane-badge.on{background:rgba(34,197,94,.16);border-color:rgba(34,197,94,.52);color:#4ade80;}
    .lane-badge.stop{background:rgba(239,68,68,.20);border-color:rgba(239,68,68,.58);color:#fca5a5;}
    .lane-stage{position:relative;z-index:2;flex:1 1 auto;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:8px 0 4px;}
    .barrier-bar{position:relative;width:82%;height:6px;border-radius:3px;transform-origin:left center;background:repeating-linear-gradient(90deg,#f5b800,#f5b800 8px,#111 8px,#111 14px);box-shadow:0 0 8px rgba(0,0,0,.6);transition:transform .52s cubic-bezier(.22,1,.36,1),box-shadow .3s ease;}
    .barrier-bar.is-open{transform:rotate(-54deg) translateY(-5px);box-shadow:0 0 12px rgba(34,197,94,.55);}
    .barrier-bar.is-locked{background:repeating-linear-gradient(90deg,#ef4444,#ef4444 8px,#111 8px,#111 14px);box-shadow:0 0 12px rgba(239,68,68,.62);}
    .stop-line{width:86%;border-top:2px dashed rgba(239,68,68,.72);margin:6px 0 2px;text-align:center;font-family:var(--fm);font-size:8.5px;font-weight:700;letter-spacing:.75px;color:#f87171;padding-top:2px;}
    .ir-beam{width:82%;height:2px;margin:4px 0;background:rgba(100,116,139,.34);border-radius:2px;transition:all .25s ease;}
    .ir-beam.on{background:#f59e0b;box-shadow:0 0 10px rgba(245,158,11,.95);}
    .lane-car-slot{position:relative;height:80px;width:58px;display:flex;align-items:center;justify-content:center;}
    .lane-car-slot .car-svg{width:46px;height:74px;animation:none;opacity:0;transition:opacity .3s ease;}
    .lane-car-slot .beam-l,.lane-car-slot .beam-r{animation:headPulse 2s ease-in-out infinite;}
    .lane-car-slot.state-wait .car-svg{opacity:1;animation:entryWait .55s cubic-bezier(.22,1,.36,1) forwards;}
    .lane-car-slot.state-pass .car-svg{opacity:1;animation:entryPass .9s ease-in forwards;}
    .lane-car-slot.state-stop .car-svg{opacity:1;animation:exitArrive .6s cubic-bezier(.22,1,.36,1) forwards;}
    .lane-car-slot.state-stop .brake-l{animation:brakeGlow 1.05s ease-in-out infinite;}
    .lane-car-slot.state-leave .car-svg{opacity:1;animation:exitLeave .9s ease-in forwards;}
    .lane-idle-txt{position:absolute;font-family:var(--fm);font-size:9.5px;letter-spacing:.6px;color:#64748b;text-align:center;line-height:1.3;}
    .lane-car-slot:not(.state-idle) .lane-idle-txt{display:none;}
    .kiosk-box{position:relative;z-index:2;border-radius:9px;padding:7px 8px;border:1px solid rgba(255,255,255,.12);background:#070a0f;text-align:center;font-family:var(--fm);}
    .kiosk-box.is-pending{border-color:rgba(239,68,68,.58);background:rgba(62,18,22,.72);animation:payBlink 1.8s ease-in-out infinite;}
    .kiosk-box.is-paid{border-color:rgba(34,197,94,.55);background:rgba(16,48,29,.66);}
    .kiosk-lbl{font-size:8.5px;letter-spacing:.8px;color:#94a3b8;text-transform:uppercase;}
    .kiosk-val{font-family:var(--fd);font-size:19px;font-weight:800;line-height:1.1;color:#fff;margin:2px 0;}
    .kiosk-box.is-pending .kiosk-val{color:#fbbf24;}
    .kiosk-box.is-paid .kiosk-val{color:#4ade80;}
    .kiosk-sub{font-size:8.5px;color:#cbd5e1;letter-spacing:.35px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .deck-center{position:relative;overflow:hidden;border-radius:13px;padding:10px 10px 8px;border:1px solid rgba(255,255,255,.09);display:flex;flex-direction:column;justify-content:space-between;background:radial-gradient(ellipse 80% 50% at 50% 0%,rgba(245,184,0,.07),transparent 65%),#0a0e14;}
    .deck-center::after{content:"";position:absolute;left:0;right:0;top:0;height:30px;pointer-events:none;background:linear-gradient(180deg,rgba(245,184,0,.09),transparent);animation:radarSweep 5.6s linear infinite;}
    .deck-center .bays-grid{margin-bottom:8px;position:relative;z-index:2;flex:1 1 auto;}
    .bay .car-svg{width:52px;height:84px;animation:none;}
    .bay.is-entering .car-svg{animation:parkDriveIn .62s cubic-bezier(.22,1,.36,1) forwards;}
    .bay.occ .beam-l,.bay.occ .beam-r{animation:headPulse 2.8s ease-in-out infinite;}
    .bay-waves{position:absolute;inset:0;pointer-events:none;display:flex;align-items:center;justify-content:center;opacity:0;}
    .bay.occ .bay-waves{opacity:1;}
    .bay-waves::before,.bay-waves::after{content:"";position:absolute;width:66px;height:66px;border-radius:50%;border:1px solid rgba(245,184,0,.28);animation:wavePing 2.6s ease-out infinite;}
    .bay-waves::after{animation-delay:1.3s;}
    .bay-id{position:relative;z-index:2;font-family:var(--fm);font-size:9.5px;color:#fbbf24;letter-spacing:.45px;min-height:13px;}
    .drive-strip{position:relative;z-index:2;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 10px;border-radius:8px;background:#070a0f;border:1px dashed rgba(255,255,255,.11);font-family:var(--fm);font-size:9.5px;letter-spacing:.7px;color:#94a3b8;text-transform:uppercase;}
    .drive-chev{color:var(--gold);letter-spacing:3px;font-weight:700;animation:chevronFlow 1.8s ease-in-out infinite;}
    .drive-strip.is-exit .drive-chev{color:#f87171;}
    .drive-strip.is-go .drive-chev{color:#4ade80;}
    .ai-deck{grid-template-columns:184px minmax(0,1fr) 236px;}
    .hud-box{border-radius:12px;padding:11px 13px;background:#0b0e14;border:1px solid rgba(255,255,255,.09);display:flex;flex-direction:column;justify-content:center;gap:5px;}
    .hud-title{font-family:var(--fd);font-size:13px;font-weight:700;letter-spacing:.95px;color:var(--gold);text-transform:uppercase;border-bottom:1px solid rgba(255,255,255,.08);padding-bottom:4px;margin-bottom:2px;}
    .hud-row{display:flex;justify-content:space-between;gap:8px;font-family:var(--fm);font-size:10.8px;}
    .hud-row span:first-child{color:var(--muted);}
    .hud-row b{color:#f8fafc;text-align:right;word-break:break-word;}
    .hud-row b.warn-t{color:#fbbf24;}
    .hud-row b.ok-t{color:#4ade80;}
    .hud-row b.err-t{color:#f87171;}
    @media(max-width:1040px){
      .traffic-deck{grid-template-columns:1fr;}
      .lane-panel{min-height:112px;flex-direction:row;align-items:center;gap:10px;padding:10px 12px;}
      .lane-panel::before{display:none;}
      .lane-head{flex-direction:column;align-items:flex-start;gap:4px;min-width:74px;}
      .lane-stage{flex-direction:row;gap:10px;padding:0;}
      .barrier-bar{width:46px;}
      .stop-line,.ir-beam{width:42px;}
      .lane-car-slot{height:70px;width:52px;}
      .kiosk-box{min-width:118px;}
      .ai-deck{grid-template-columns:176px 1fr;}
      .hud-box{grid-column:1/-1;}
    }
    @media(max-width:640px){
      .exit-seq{grid-template-columns:repeat(2,minmax(0,1fr));}
      .ai-deck{grid-template-columns:1fr;}
      .lane-panel{flex-wrap:wrap;}
      .drive-strip{font-size:8.5px;padding:5px 7px;}
    }
  </style>
  <style id="stage31-polish">
    table[data-tbl="sessions"]{width:100%;min-width:0;font-size:11.8px;}
    table[data-tbl="sessions"] th,table[data-tbl="sessions"] td{padding:7px 6px;vertical-align:middle;}
    table[data-tbl="sessions"] th{white-space:normal;line-height:1.2;}
    table[data-tbl="sessions"] td:nth-child(4),table[data-tbl="sessions"] td:nth-child(5),table[data-tbl="sessions"] td:nth-child(6),table[data-tbl="sessions"] td:nth-child(7),table[data-tbl="sessions"] td:nth-child(8){white-space:normal;line-height:1.25;max-width:86px;font-family:var(--fm);font-size:11px;}
    @media(max-width:640px){
      table[data-tbl="sessions"]{min-width:720px;}
      form[data-form="clock"]{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}
      form[data-form="clock"]>label,form[data-form="clock"]>span:first-child{flex:0 0 100%;}
      form[data-form="clock"] select{flex:1 1 auto;min-width:0;}
      form[data-form="clock"] button,form[data-form="clock"] input[type="submit"]{flex:0 0 auto;}
    }
  </style>
  <style id="stage9-road-following-svj-motion">
    .sequence-panel{padding:10px 14px 12px;margin:0 0 14px;border:1px solid rgba(255,255,255,.10);border-radius:13px;background:#080c13;}
    .sequence-title{margin:0 0 8px;color:var(--gold-hi);font:800 12px var(--fm);letter-spacing:1.2px;text-transform:uppercase;}
    .sequence-panel .exit-seq{margin:0;grid-template-columns:repeat(4,minmax(0,1fr));}
    .facility-map-scroll{width:100%;overflow-x:auto;overscroll-behavior-x:contain;-webkit-overflow-scrolling:touch;border-radius:14px;scrollbar-color:#64748b #101722;}
    .facility-map{position:relative;isolation:isolate;min-width:850px;min-height:302px;overflow:hidden;border:1px solid rgba(148,163,184,.24);border-radius:14px;background:#080d15;box-shadow:inset 0 0 0 1px rgba(255,255,255,.025),0 12px 30px rgba(0,0,0,.32);}
    .map-hazard{position:absolute;left:0;right:0;height:7px;z-index:5;background:repeating-linear-gradient(45deg,#f5b800 0 9px,#111827 9px 18px);opacity:.78;}
    .map-hazard-top{top:0;}.map-hazard-bottom{bottom:0;}
    .map-upper-zone{position:relative;height:180px;padding:17px 16px 8px;background:linear-gradient(180deg,rgba(24,32,44,.72),rgba(8,13,21,.16));}
    .facility-map .bays-grid{position:relative;z-index:2;width:61%;margin:0 0 0 17%;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;}
    .facility-map .bay{min-height:145px;padding:7px 5px 6px;border-style:dashed;border-radius:10px;background:linear-gradient(180deg,#121b29,#080e17);}
    .facility-map .bay::before{inset:6px 5px 5px;border-style:dashed;}
    .facility-map .bay-label{font-size:10px;letter-spacing:.7px;}
    .facility-map .bay-led{height:4px;width:58%;}
    .facility-map .bay-slot{height:78px;min-height:78px;display:flex;align-items:center;justify-content:center;}
    .facility-map .bay-slot .svj-svg{width:39px;height:78px;filter:drop-shadow(0 5px 5px rgba(0,0,0,.42));}
    .facility-map .bay.car-moving .bay-slot .svj-svg{visibility:hidden;}
    .facility-map .bay.car-moving .bay-slot .open-p{visibility:hidden;}
    .facility-map .bay .open-p{width:31px;height:31px;border-radius:8px;font-size:18px;}
    .facility-map .bay-id{font-size:8px;min-height:10px;}
    .facility-map .bay-state{font-size:9px;letter-spacing:.6px;}
    .map-stop-warning{position:absolute;z-index:3;right:15px;top:20px;width:20%;min-width:158px;padding:8px 9px;border:1px solid rgba(239,68,68,.65);border-radius:9px;background:rgba(42,13,20,.82);box-shadow:0 0 18px rgba(239,68,68,.08);}
    .map-warning-title{display:flex;align-items:center;gap:6px;color:#fca5a5;font:800 9px var(--fm);letter-spacing:.35px;}
    .warning-icon{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;background:#ef4444;color:#fff;font:900 11px var(--fb);}
    .map-warning-copy{margin:3px 0 7px;color:#fecaca;font:700 8px var(--fm);line-height:1.35;}
    .map-stop-warning .kiosk-box{padding:5px 6px;border-radius:6px;background:rgba(8,12,18,.92);}
    .map-stop-warning .kiosk-lbl{font-size:7px;letter-spacing:.55px;}
    .map-stop-warning .kiosk-val{font-size:17px;}
    .map-stop-warning .kiosk-sub{font-size:7px;}
    .road-surface{position:relative;height:133px;overflow:hidden;background:linear-gradient(180deg,#182332 0%,#111a27 17%,#111a27 83%,#182332 100%);border-top:1px solid rgba(148,163,184,.28);border-bottom:1px solid rgba(148,163,184,.28);}
    .road-surface::before,.road-surface::after{content:"";position:absolute;left:0;right:0;height:1px;background:rgba(148,163,184,.22);pointer-events:none;}
    .road-surface::before{top:10px;}.road-surface::after{bottom:10px;}
    .road-center-dashes{position:absolute;left:14%;right:13%;top:50%;height:2px;transform:translateY(-50%);background:repeating-linear-gradient(90deg,rgba(203,213,225,.58) 0 15px,transparent 15px 31px);opacity:.38;}
    .road-edge{position:absolute;left:0;right:0;height:3px;opacity:.7;background:repeating-linear-gradient(90deg,rgba(245,184,0,.75) 0 12px,transparent 12px 23px);}
    .road-edge-top{top:0;}.road-edge-bottom{bottom:0;}
    .road-anpr{position:absolute;top:10px;z-index:4;color:#7dd3fc;font:700 8px var(--fm);letter-spacing:.45px;white-space:nowrap;}
    .anpr-entry{left:2.1%;}.anpr-exit{right:1.1%;}
    .road-ir-label{position:absolute;z-index:4;top:103px;color:#a7f3d0;font:700 8px var(--fm);letter-spacing:.6px;}
    .ir1-label{left:10.1%;}.ir2-label{right:14.4%;color:#fca5a5;}
    #entry-lane.lane-panel,#exit-lane.lane-panel{position:absolute;z-index:4;top:14px;width:82px;height:105px;min-height:0;padding:0;display:block;overflow:visible;border:0;border-radius:0;background:transparent;box-shadow:none;}
    #entry-lane.lane-panel{left:10.5%;}#exit-lane.lane-panel{right:12.4%;}
    #entry-lane.lane-panel::before,#exit-lane.lane-panel::before{display:none;}
    .road-gate-caption{position:absolute;top:0;left:50%;transform:translateX(-50%);color:#fcd34d;font:800 8px var(--fm);letter-spacing:.45px;white-space:nowrap;}
    #entry-gate-badge,#exit-gate-badge{position:absolute;top:13px;left:50%;transform:translateX(-50%);font-size:7px;padding:2px 5px;z-index:4;}
    .road-gate-post{position:absolute;left:50%;top:38px;width:8px;height:8px;border-radius:2px;transform:translateX(-50%);background:#f5b800;box-shadow:0 0 7px rgba(245,184,0,.4);}
    #entry-barrier.barrier-bar,#exit-barrier.barrier-bar{position:absolute;left:50%;top:43px;width:5px;height:58px;margin:0;border-radius:3px;transform:translateX(-50%);transform-origin:50% 4px;background:repeating-linear-gradient(180deg,#f5b800 0 8px,#111827 8px 14px);box-shadow:0 0 8px rgba(0,0,0,.65);}
    #entry-barrier.barrier-bar.is-open,#exit-barrier.barrier-bar.is-open{transform:translateX(-50%) rotate(58deg);box-shadow:0 0 11px rgba(34,197,94,.55);}
    #exit-barrier.barrier-bar.is-locked{background:repeating-linear-gradient(180deg,#ef4444 0 8px,#111827 8px 14px);box-shadow:0 0 10px rgba(239,68,68,.65);}
    #entry-beam.ir-beam,#exit-beam.ir-beam{position:absolute;top:34px;left:10%;width:2px;height:66px;margin:0;background:rgba(100,116,139,.5);border-radius:2px;}
    #entry-beam.ir-beam{left:12%;}#exit-beam.ir-beam{left:12%;}
    #entry-beam.ir-beam.on{background:#22c55e;box-shadow:0 0 9px #22c55e;}#exit-beam.ir-beam.on{background:#ef4444;box-shadow:0 0 9px #ef4444;}
    #entry-car-slot.lane-car-slot,#exit-car-slot.lane-car-slot{position:absolute;z-index:5;display:flex;align-items:center;justify-content:center;width:116px;height:54px;overflow:visible;}
    #entry-car-slot.lane-car-slot{left:calc(100% + 8px);top:37px;}
    #exit-car-slot.lane-car-slot{right:calc(100% + 16px);top:37px;}
    #entry-car-slot .road-car-svg,#exit-car-slot .road-car-svg{display:block;width:108px;height:49px;opacity:0;transform:none;filter:drop-shadow(0 5px 4px rgba(0,0,0,.48));transition:opacity .22s ease;}
    #entry-car-slot.state-wait .road-car-svg{opacity:1;animation:roadEntryWait .55s ease-out forwards;}
    #entry-car-slot.state-pass .road-car-svg{opacity:1;animation:roadEntryPass .8s ease-in forwards;}
    #exit-car-slot.state-stop .road-car-svg{opacity:1;animation:roadExitStop .48s ease-out forwards;}
    #exit-car-slot.state-stop .road-car-svg rect:nth-of-type(7){filter:drop-shadow(0 0 5px #ef4444);}
    #exit-car-slot.state-leave .road-car-svg{opacity:1;animation:roadExitLeave .85s ease-in forwards;}
    @keyframes roadEntryWait{from{opacity:0;transform:translateX(-22px);}to{opacity:1;transform:translateX(0);}}
    @keyframes roadEntryPass{from{opacity:1;transform:translateX(0);}to{opacity:0;transform:translateX(54px);}}
    @keyframes roadExitStop{from{opacity:0;transform:translateX(30px);}to{opacity:1;transform:translateX(0);}}
    @keyframes roadExitLeave{from{opacity:1;transform:translateX(0);}to{opacity:0;transform:translateX(48px);}}
    .road-car-id{position:absolute;top:-9px;left:50%;transform:translateX(-50%);padding:2px 6px;border:1px solid rgba(245,184,0,.55);border-radius:4px;background:#080c12;color:#fde68a;font:700 7px var(--fm);white-space:nowrap;}
    #entry-car-slot.state-idle .road-car-id,#exit-car-slot.state-idle .road-car-id{display:none;}
    #entry-car-slot .lane-idle-txt,#exit-car-slot .lane-idle-txt{position:absolute;top:12px;color:#64748b;font:700 7px var(--fm);text-align:center;white-space:nowrap;}
    #entry-car-slot:not(.state-idle) .lane-idle-txt,#exit-car-slot:not(.state-idle) .lane-idle-txt{display:none;}
    #entry-car-slot:not(.state-idle) .road-car-id,#exit-car-slot:not(.state-idle) .road-car-id{display:block;}
    .road-gate-state{position:absolute;top:83px;left:50%;transform:translateX(-50%);width:90px;text-align:center;color:#94a3b8;font:700 7px var(--fm);letter-spacing:.35px;white-space:nowrap;}
    .road-gate-state b{color:#e2e8f0;margin-left:3px;}
    .road-gate-state span{display:block;max-width:90px;overflow:hidden;text-overflow:ellipsis;color:#64748b;font-size:6.5px;}
    .road-flow-strip{position:absolute;z-index:2;left:29%;right:31%;top:50%;transform:translateY(-50%);display:flex;align-items:center;justify-content:space-between;gap:7px;padding:5px 9px;border:1px dashed rgba(203,213,225,.15);border-radius:6px;background:rgba(8,13,21,.62);color:#94a3b8;font:700 8px var(--fm);letter-spacing:.7px;text-align:center;white-space:nowrap;}
    .road-flow-strip .road-flow-arrow{color:#f5b800;letter-spacing:2px;animation:chevronFlow 1.8s ease-in-out infinite;}
    .road-flow-strip.is-exit{color:#fecaca;border-color:rgba(239,68,68,.4);}.road-flow-strip.is-exit .road-flow-arrow{color:#f87171;}
    .road-flow-strip.is-go .road-flow-arrow{color:#4ade80;}
    .road-stop-label{position:absolute;z-index:3;right:21.4%;top:7px;padding:2px 5px;border-left:2px dashed #ef4444;border-right:2px dashed #ef4444;color:#fca5a5;background:rgba(40,12,18,.5);font:800 7px var(--fm);letter-spacing:.5px;white-space:nowrap;}
    .map-bottom-caption{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 13px;color:#94a3b8;background:#080c13;font:700 8px var(--fm);letter-spacing:.55px;white-space:nowrap;}
    .map-bottom-caption b{color:#f5b800;letter-spacing:2px;}
    .facility-map .bay-slot>.svj-svg{transform:rotate(0deg);transform-origin:50% 50%;}
    @media(max-width:700px){
      .sequence-panel .exit-seq{grid-template-columns:repeat(2,minmax(0,1fr));}
      .card-head{flex-wrap:wrap;align-items:flex-start;gap:6px;}
      .card-meta{white-space:normal;text-align:right;}
      .facility-map-scroll{width:100%;overflow:hidden;}
      .facility-map{width:100%;min-width:0;max-width:100%;min-height:0;height:auto;overflow:hidden;}
      .map-upper-zone{height:clamp(126px,34vw,148px);padding:9px 2px 5px;overflow:hidden;}
      .facility-map .bays-grid{
        position:absolute;left:15%;top:9px;width:59%;margin:0;
        grid-template-columns:repeat(4,minmax(0,1fr));gap:3px;
      }
      .facility-map .bay{min-width:0;min-height:clamp(100px,27vw,116px);padding:5px 2px 4px;border-radius:7px;}
      .facility-map .bay::before{inset:4px 3px 4px;border-width:1px;}
      .facility-map .bay-label{font-size:clamp(7px,1.7vw,9px);letter-spacing:.2px;white-space:nowrap;}
      .facility-map .bay-led{height:3px;width:62%;}
      .facility-map .bay-slot{height:clamp(46px,13vw,56px);min-height:clamp(46px,13vw,56px);}
      .facility-map .bay-slot .svj-svg{width:clamp(21px,5.6vw,27px);height:clamp(42px,11.2vw,54px);}
      .facility-map .bay .open-p{width:clamp(17px,4.8vw,22px);height:clamp(17px,4.8vw,22px);font-size:clamp(10px,2.8vw,13px);border-radius:5px;}
      .facility-map .bay-id{font-size:clamp(5px,1.35vw,6.8px);min-height:8px;overflow:hidden;text-overflow:ellipsis;}
      .facility-map .bay-state{font-size:clamp(5.8px,1.5vw,7px);letter-spacing:0;padding:2px 2px;white-space:nowrap;}
      .map-stop-warning{right:1%;top:9px;width:24%;min-width:0;padding:4px 3px;border-radius:7px;}
      .map-warning-title{font-size:clamp(4.8px,1.25vw,6px);letter-spacing:0;gap:2px;line-height:1.15;}
      .warning-icon{width:9px;height:9px;font-size:6px;flex:0 0 auto;}
      .map-warning-copy{margin:2px 0 3px;font-size:clamp(4px,1.05vw,5px);line-height:1.15;}
      .map-stop-warning .kiosk-box{padding:3px 2px;border-radius:5px;}
      .map-stop-warning .kiosk-lbl{font-size:clamp(4px,1.05vw,5px);letter-spacing:0;}
      .map-stop-warning .kiosk-val{font-size:clamp(10px,2.8vw,14px);margin:1px 0;}
      .map-stop-warning .kiosk-sub{font-size:clamp(4px,1.05vw,5px);letter-spacing:0;line-height:1.1;}
      .road-surface{height:clamp(82px,22vw,96px);}
      .road-anpr{top:4px;font-size:clamp(4.5px,1.15vw,5.8px);letter-spacing:0;}
      .anpr-entry{left:1%;}.anpr-exit{right:1%;}
      .road-ir-label{top:auto;bottom:4px;font-size:clamp(5px,1.25vw,6px);}
      .ir1-label{left:8%;}.ir2-label{right:8%;}
      #entry-lane.lane-panel,#exit-lane.lane-panel{top:6px;width:46px;height:67px;}
      #entry-lane.lane-panel{left:7%;}#exit-lane.lane-panel{right:7%;}
      .road-gate-caption{font-size:clamp(4.8px,1.25vw,6px);letter-spacing:0;}
      #entry-gate-badge,#exit-gate-badge{top:10px;font-size:5px;padding:1px 3px;}
      .road-gate-post{top:28px;width:6px;height:6px;}
      #entry-barrier.barrier-bar,#exit-barrier.barrier-bar{top:33px;height:36px;width:4px;}
      #entry-beam.ir-beam,#exit-beam.ir-beam{top:25px;height:43px;}
      .road-gate-state{top:57px;width:48px;font-size:5px;letter-spacing:0;}
      .road-gate-state span{max-width:48px;font-size:4.8px;}
      .road-flow-strip{left:19%;right:19%;padding:3px 4px;gap:2px;font-size:clamp(4.8px,1.2vw,5.8px);letter-spacing:0;overflow:hidden;}
      .road-stop-label{right:17%;top:3px;font-size:clamp(4.6px,1.15vw,5.6px);letter-spacing:0;padding:1px 3px;}
      .map-bottom-caption{font-size:clamp(4.5px,1.15vw,5.8px);padding:5px 5px;gap:3px;letter-spacing:0;white-space:normal;flex-wrap:wrap;}
      .animated-vehicle{width:28px;height:56px;}
      .animated-vehicle-tag{top:-15px;padding:2px 4px;font-size:6px;}
    }
    @media(max-width:430px){
      .map-warning-copy{display:none;}
      .map-stop-warning .kiosk-sub{white-space:normal;line-height:1.05;}
      .sequence-panel{padding:8px 9px;}
      .sequence-panel .exit-seq{gap:5px;}
      .seq-step{padding:7px 4px;min-width:0;}
      .seq-step b{font-size:8px;}
      .seq-step span{font-size:7px;}
    }
    .animated-vehicle{position:absolute;z-index:9;left:0;top:0;width:42px;height:84px;display:flex;align-items:center;justify-content:center;opacity:0;visibility:hidden;pointer-events:none;will-change:transform;transition:none!important;transform:translate3d(-80px,0,0) translate(-50%,-50%) rotate(90deg);filter:drop-shadow(0 7px 6px rgba(0,0,0,.58));}
    @media(max-width:700px){.animated-vehicle{width:28px;height:56px;}.animated-vehicle-tag{top:-15px;padding:2px 4px;font-size:6px;}}
    .animated-vehicle.is-visible{opacity:1;visibility:visible;}
    .animated-vehicle[data-phase="payment"]{filter:drop-shadow(0 7px 6px rgba(0,0,0,.58));}
    .animated-vehicle-shell,.animated-vehicle-shell svg{display:block;width:100%;height:100%;}
    .animated-vehicle-tag{position:absolute;z-index:2;top:-20px;left:50%;transform:translateX(-50%);padding:3px 6px;border:1px solid rgba(245,184,0,.68);border-radius:5px;background:#090d14;color:#fde68a;font:800 8px var(--fm);white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.35);}
    .animated-vehicle[data-phase="payment"] .animated-vehicle-tag{border-color:rgba(239,68,68,.7);color:#fecaca;}
    .animated-vehicle[data-phase="outside"] .animated-vehicle-tag{border-color:rgba(34,197,94,.7);color:#bbf7d0;}
    .facility-map .bay.car-moving .bay-id{color:#fbbf24;}
    @media(prefers-reduced-motion:reduce){.facility-map *,.sequence-panel *{animation:none!important;transition:none!important;}}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="logo-mark" aria-hidden="true">P</span>
        <div>
          <h1>Smart Parking Admin</h1>
          <div class="brand-sub">SMART PARKING &bull; LIVE GATE TELEMETRY &bull; STAGE 2 AI (30-MIN HORIZON)</div>
        </div>
      </div>
      <div class="top-actions">
        <a class="btn-nav" href="/">Driver Portal</a>
        <form method="post" action="/admin/logout">
          <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
          <button class="btn-logout" type="submit">Admin Logout</button>
        </form>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="status-strip anim-in d1">
      <div class="status-msg"><b>Status</b> <span id="last-event">{{ state.last_event }}</span></div>
      <div class="pill-row">
        <span id="live-pill" class="pill pill-live"><span class="pill-dot"></span>Live</span>
        {% set _r = (state.ai_risk or '')|upper %}
        <span id="risk-pill" class="pill {{ 'pill-risk-high' if ('HIGH' in _r or 'FULL' in _r) else ('pill-risk-med' if ('MED' in _r or 'MOD' in _r) else ('pill-risk-low' if 'LOW' in _r else '')) }}"><span class="pill-dot"></span>AI: {{ state.ai_risk }}</span>
        <span id="mode-pill" class="pill pill-gold">{{ "DEMO (10s = 1hr)" if demo else "REAL TIME" }}</span>
        <span id="serial-pill" class="pill">Serial: {{ "LIVE" if use_serial else "SIM" }}</span>
      </div>
    </section>

    <div id="warn-hw-sync" class="card warn {{ '' if (use_serial and not state.hw_synced) else 'hidden' }}">
      <b>Waiting for initial hardware sensor packet (P:/S:)</b> &mdash; displayed bay counts are recovered from SQLite and Blynk sync is paused until live readings arrive.
    </div>
    <div id="warn-hw-mismatch" class="card warn {{ '' if state.hw_free_mismatch else 'hidden' }}">
      <b>Sensor Count Mismatch:</b> controller reported FREE=<span id="mismatch-reported">{{ state.hw_free_reported }}</span>, using bay-derived free count (<span id="mismatch-derived">{{ state.free_slots }}</span>) instead.
    </div>

    <section class="card anim-in d2">
      <div class="card-head">
        <h3>Live Bays &amp; Hardware Deck</h3>
        <span class="card-meta" id="free-count-label">{{ state.free_slots }} / 4 Free</span>
      </div>
      <div class="sequence-panel">
        <div class="sequence-title">EXIT SEQUENCE:</div>
        <div class="exit-seq" id="exit-seq">
        <div id="seq-1" class="seq-step {{ 'is-done' if (state.pending_exit or state.exit_authorized) else ('is-active' if (state.ir2 or state.exit_scan_requested) else '') }}"><b>1. Car Stops at IR2</b><span id="seq-1-note">{{ 'ACTIVE' if (state.ir2 or state.exit_scan_requested or state.pending_exit or state.exit_authorized) else 'WAITING FOR VEHICLE' }}</span></div>
        <div id="seq-2" class="seq-step {{ 'is-done' if state.exit_authorized else ('is-active' if state.pending_exit else '') }}"><b>2. Prompt Fee</b><span id="seq-fee">{{ ('PROMPT: RM ' + '%.2f'|format(state.pending_exit.fee)) if state.pending_exit else ('PAYMENT CONFIRMED' if state.exit_authorized else 'WAITING FOR EXIT SCAN') }}</span></div>
        <div id="seq-3" class="seq-step {{ 'is-done' if state.exit_authorized else ('is-pay' if state.pending_exit else '') }}"><b>3. Pay at Kiosk</b><span id="seq-3-note">{{ 'PAID' if state.exit_authorized else ('PENDING' if state.pending_exit else 'AWAITING PAYMENT') }}</span></div>
        <div id="seq-4" class="seq-step {{ ('is-done' if state.exit_authorized.get('ir2_cleared') else 'is-active') if state.exit_authorized else '' }}"><b>4. Gate Opens</b><span id="seq-4-note">{{ 'EXIT CLEARED' if (state.exit_authorized and state.exit_authorized.get('ir2_cleared')) else ('GATE RELEASED' if state.exit_authorized else 'LOCKED') }}</span></div>
        </div>
      </div>
      <div class="facility-map-scroll" aria-label="Horizontal parking facility map">
        <div class="facility-map" id="facility-map">
          <div class="map-hazard map-hazard-top" aria-hidden="true"></div>

          <div class="map-upper-zone">
                      <div class="bays-grid" id="bays-grid">
            {% for b in state.bays %}
            {% set _idx = loop.index %}
            {% set _ns = namespace(vid='') %}
            {% if b %}
              {% for r in rows %}
                {% if not _ns.vid and r.bay_number is not none and (r.bay_number|int) == _idx and r.session_status in ('ACTIVE','PAYMENT_PENDING','EXIT_AUTHORIZED') %}{% set _ns.vid = r.vehicle_id %}{% endif %}
              {% endfor %}
            {% endif %}
            <div class="bay {{ 'occ' if b else 'free' }}" data-bay="{{ _idx }}" data-vehicle-id="{{ _ns.vid if b else '' }}">
              <div class="bay-led"></div>
              <div class="bay-waves" aria-hidden="true"></div>
              <div class="bay-label">BAY 0{{ _idx }}</div>
              <div class="bay-slot">
                {% if b %}
                {{ lambo_svg|safe }}
                {% else %}
                <div class="open-p">P</div>
                {% endif %}
              </div>
              <div class="bay-id">{{ _ns.vid if b else '' }}</div>
              <div class="bay-state">{{ 'OCCUPIED' if b else 'EMPTY' }}</div>
            </div>
            {% endfor %}
          </div>
            <div class="map-stop-warning" role="status" aria-live="polite">
              <div class="map-warning-title"><span class="warning-icon">!</span> STOP &amp; PAY BEFORE EXIT</div>
              <div class="map-warning-copy">GATE LOCKED UNTIL PAYMENT IS CONFIRMED</div>
              <div id="exit-kiosk" class="kiosk-box {{ 'is-pending' if state.pending_exit else ('is-paid' if state.exit_authorized else '') }}">
                <div class="kiosk-lbl">EXIT PAYMENT KIOSK</div>
                <div id="exit-kiosk-val" class="kiosk-val">{{ ('RM ' + '%.2f'|format(state.pending_exit.fee)) if (state.pending_exit and state.pending_exit.fee is not none) else ('UNPAID' if state.pending_exit else ('PAID' if state.exit_authorized else 'READY')) }}</div>
                <div id="exit-kiosk-sub" class="kiosk-sub">{% if state.pending_exit %}{{ state.pending_exit.vehicle_id }} - UNPAID{% elif state.exit_authorized %}{{ state.exit_authorized.vehicle_id }} - PAID{% else %}PAY BEFORE EXIT{% endif %}</div>
              </div>
            </div>
          </div>

          <div class="road-surface" id="road-surface">
            <div class="road-edge road-edge-top" aria-hidden="true"></div>
            <div class="road-center-dashes" aria-hidden="true"></div>
            <div class="road-edge road-edge-bottom" aria-hidden="true"></div>

            <div class="road-anpr anpr-entry">ANPR CAM #1</div>
            <div class="road-ir-label ir1-label">IR1</div>
            <div id="entry-lane" class="lane-panel road-gate-unit entry-gate-unit {{ '' if state.gate_in else ('is-stopped' if (state.ir1 or state.entry_scan_requested or state.pending_entry) else 'is-idle') }}">
              <div class="road-gate-caption">ENTRY GATE</div>
              <span id="entry-gate-badge" class="lane-badge {{ 'on' if state.gate_in else '' }}">{{ 'OPEN' if state.gate_in else 'CLOSED' }}</span>
              <span class="road-gate-post" aria-hidden="true"></span>
              <div id="entry-barrier" class="barrier-bar {{ 'is-open' if state.gate_in else '' }}" aria-label="Entry barrier"></div>
              <div id="entry-beam" class="ir-beam {{ 'on' if state.ir1 else '' }}" title="IR1 Entry Beam"></div>
              <div class="road-gate-state">ENTRY <b id="entry-kiosk-val">{{ 'GO' if state.gate_in else ('SCAN' if state.entry_scan_requested else 'HOLD') }}</b><span id="entry-kiosk-sub">{{ state.pending_entry.vehicle_id if state.pending_entry else ('IR1 ACTIVE' if state.ir1 else 'STANDBY') }}</span></div>
            </div>

            <div id="drive-strip" class="drive-strip road-flow-strip {{ 'is-exit' if state.pending_exit else ('is-go' if (state.gate_in or state.gate_out or state.exit_authorized) else '') }}">
              <span class="road-flow-arrow" aria-hidden="true">&#8250;&#8250;&#8250;</span>
              <span id="drive-msg">{% if state.pending_exit %}STOP AT EXIT KIOSK - PAY FIRST{% elif state.exit_authorized %}EXIT RELEASED - DRIVE OUT{% elif state.gate_in %}ENTRY GATE OPEN - PROCEED{% else %}ONE-WAY TRAFFIC CORRIDOR{% endif %}</span>
              <span class="road-flow-arrow" aria-hidden="true">&#8250;&#8250;&#8250;</span>
            </div>

            <div class="road-stop-label">STOP &amp; PAY</div>
            <div class="road-ir-label ir2-label">IR2</div>
            <div class="road-anpr anpr-exit">ANPR CAM #2</div>
            <div id="exit-lane" class="lane-panel road-gate-unit exit-gate-unit {{ 'is-stopped' if state.pending_exit else ('' if (state.gate_out or state.exit_authorized) else 'is-idle') }}">
              <div class="road-gate-caption">EXIT GATE</div>
              <span id="exit-gate-badge" class="lane-badge {{ 'on' if (state.gate_out or state.exit_authorized) else ('stop' if state.pending_exit else '') }}">{{ 'OPEN' if (state.gate_out or state.exit_authorized) else ('LOCKED' if state.pending_exit else 'CLOSED') }}</span>
              <span class="road-gate-post" aria-hidden="true"></span>
              <div id="exit-barrier" class="barrier-bar {{ 'is-open' if (state.gate_out or state.exit_authorized) else ('is-locked' if state.pending_exit else '') }}" aria-label="Exit barrier"></div>
              <div id="exit-beam" class="ir-beam {{ 'on' if (state.ir2 or state.pending_exit) else '' }}" title="IR2 Exit Beam"></div>
            </div>
          </div>
          <div id="animated-vehicle" class="animated-vehicle" aria-live="polite" aria-label="Vehicle movement on the parking map">
            <div id="animated-vehicle-tag" class="animated-vehicle-tag"></div>
            <div class="animated-vehicle-shell">{{ lambo_svg|safe }}</div>
          </div>
          <div class="map-bottom-caption"><span>ENTRY LANE</span><b aria-hidden="true">&#8250;&#8250;&#8250;</b><span>CONTINUOUS HORIZONTAL ROADWAY</span><b aria-hidden="true">&#8250;&#8250;&#8250;</b><span>EXIT LANE</span></div>
          <div class="map-hazard map-hazard-bottom" aria-hidden="true"></div>
        </div>
      </div>
      <div class="sensors-row" id="sensors-row">
        <span id="chip-gate-in" class="sensor-chip {{ 'active' if state.gate_in else '' }}"><span class="gate-ico" aria-hidden="true"><span class="gate-post"></span><span class="gate-arm"></span></span>Entry Gate: <b id="val-gate-in">{{ 'OPEN' if state.gate_in else 'CLOSED' }}</b></span>
        <span id="chip-gate-out" class="sensor-chip {{ 'active' if state.gate_out else '' }}"><span class="gate-ico" aria-hidden="true"><span class="gate-post"></span><span class="gate-arm"></span></span>Exit Gate: <b id="val-gate-out">{{ 'OPEN' if state.gate_out else 'CLOSED' }}</b></span>
        <span id="chip-ir1" class="sensor-chip {{ 'active' if state.ir1 else '' }}"><span class="ir-dot" aria-hidden="true"></span>IR1: <b id="val-ir1">{{ 'DETECTED' if state.ir1 else 'CLEAR' }}</b></span>
        <span id="chip-ir2" class="sensor-chip {{ 'active' if state.ir2 else '' }}"><span class="ir-dot" aria-hidden="true"></span>IR2: <b id="val-ir2">{{ 'DETECTED' if state.ir2 else 'CLEAR' }}</b></span>
        <span id="chip-scan-in" class="sensor-chip scan-req {{ '' if state.entry_scan_requested else 'hidden' }}"><b>[Scan Entry QR]</b></span>
        <span id="chip-scan-out" class="sensor-chip scan-req {{ '' if state.exit_scan_requested else 'hidden' }}"><b>[Scan Exit QR]</b></span>
      </div>
      <div class="ai-deck">
        <div class="gauge-box">
          <svg class="gauge-svg" viewBox="0 0 200 120" aria-label="Predicted occupancy gauge">
            <path class="gauge-track" d="M 20 100 A 80 80 0 0 1 180 100"></path>
            <path id="gauge-arc" class="gauge-arc" d="M 20 100 A 80 80 0 0 1 180 100"></path>
          </svg>
          <div class="gauge-readout">
            <div id="gauge-pct" class="gauge-pct">{{ ('%.1f'|format(state.pred_occ_pct) + '%') if state.pred_occ_pct is not none else '-' }}</div>
            <div class="gauge-cap">Predicted Load</div>
          </div>
        </div>
        <div class="ai-box" id="ai-box">
          <div><b>30-Min AI Forecast:</b>
          {% if state.pred_bays is not none %}
            <b>{{ '%.2f'|format(state.pred_bays) }} / 4 bays</b> ({{ '%.1f'|format(state.pred_occ_pct) }}%)
            | <b>P(&ge;80% Full):</b> {{ '%.1f'|format(state.fullness_prob) }}%
            | <b>Risk:</b> {{ state.ai_risk }}
          {% else %}{{ state.ai_risk }}{% endif %}</div>
          <div>{{ state.ai_debug }}</div>
          {% if state.ai_clamped_note %}<div class="ai-clamped">{{ state.ai_clamped_note }}</div>{% endif %}
        </div>
        <div class="hud-box" id="telemetry-hud">
          <div class="hud-title">Vehicle Telemetry HUD</div>
          <div class="hud-row"><span>Vehicle ID</span><b id="hud-veh">{{ state.pending_exit.vehicle_id if state.pending_exit else (state.exit_authorized.vehicle_id if state.exit_authorized else (state.pending_entry.vehicle_id if state.pending_entry else 'STANDBY')) }}</b></div>
          <div class="hud-row"><span>Position</span><b id="hud-pos">{{ 'EXIT KIOSK (IR2)' if state.pending_exit else ('EXIT RELEASE' if state.exit_authorized else ('ENTRY GATE (IR1)' if state.pending_entry else 'IDLE DECK')) }}</b></div>
          <div class="hud-row"><span>Motion</span><b id="hud-mot">{{ 'STOPPED (PAY)' if state.pending_exit else ('DEPARTING' if state.exit_authorized else ('WAITING SCAN' if state.pending_entry else 'IDLE')) }}</b></div>
          <div class="hud-row"><span>Fee Due</span><b id="hud-fee">{{ ('RM ' + '%.2f'|format(state.pending_exit.fee)) if (state.pending_exit and state.pending_exit.fee is not none) else ('UNPAID' if state.pending_exit else ('PAID' if state.exit_authorized else '-')) }}</b></div>
          <div class="hud-row"><span>Gate State</span><b id="hud-gate">{{ 'LOCKED' if state.pending_exit else ('OPEN' if (state.exit_authorized or state.gate_out or state.gate_in) else 'CLOSED') }}</b></div>
          <div class="hud-row"><span>Sensors</span><b id="hud-sens">{{ ('IR1:' + ('ON' if state.ir1 else 'OFF') + ' / IR2:' + ('ON' if state.ir2 else 'OFF')) }}</b></div>
          <div class="hud-row"><span>Deck Load</span><b id="hud-occ">{{ (4 - state.free_slots) ~ ' / 4 OCC' }}</b></div>
        </div>
      </div>
      <form class="form-row" method="post" action="/set_hour" data-form="clock">
        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
        <label for="sim-hour-select">Clock for AI test</label>
        <select id="sim-hour-select" name="sim_hour">
          <option value="live" {{ 'selected' if state.sim_hour is none else '' }}>Real Clock</option>
          <option value="9" {{ 'selected' if state.sim_hour == 9 else '' }}>09:00 (Morning Fill)</option>
          <option value="13" {{ 'selected' if state.sim_hour == 13 else '' }}>13:00 (Midday Peak)</option>
          <option value="15.5" {{ 'selected' if state.sim_hour == 15.5 else '' }}>15:30 (Afternoon Drain)</option>
          <option value="18" {{ 'selected' if state.sim_hour == 18 else '' }}>18:00 (Outside dataset -&gt; clamped)</option>
        </select>
        <button class="btn" type="submit">Apply</button>
      </form>
      <div class="hazard-line" aria-hidden="true"></div>
    </section>

    <div id="pending-entry-slot">
      {% if state.pending_entry %}
      <section class="card {{ 'alert-red' if (state.pending_entry.ambiguous or state.pending_entry_timed_out) else 'alert-green' }}" data-session-id="{{ state.pending_entry.session_id }}">
        <h3>Hardware Entry In Progress <span class="pe-flags">{% if state.pending_entry.ambiguous %}(MANUAL RECONCILIATION REQUIRED) {% endif %}{% if state.pending_entry_timed_out %}(TIMED OUT){% endif %}</span></h3>
        <p class="action-text"><b class="pe-vehicle">{{ state.pending_entry.vehicle_id }}</b> authorized (<span class="pe-elapsed">{{ state.pending_entry_elapsed_sec }}</span> s waiting) | Gate ACK: <b class="pe-ack">{{ state.pending_entry.ack_status }}</b></p>
        <div class="action-forms">
          <form method="post" action="/assign_pending_bay">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.pending_entry.session_id }}">
            <label>Manual Bay</label>
            <select name="bay"><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option></select>
            <button class="btn btn-success" type="submit">Assign Bay</button>
          </form>
          <form method="post" action="/cancel_pending_entry">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.pending_entry.session_id }}">
            <button class="btn btn-danger" type="submit">Cancel Pending Entry</button>
          </form>
        </div>
      </section>
      {% endif %}
    </div>

    {% if not use_serial %}
    <section class="card anim-in d3">
      <div class="card-head"><h3>Simulate Car Entry / Exit</h3><span class="card-meta">Software Testing</span></div>
      <div class="sim-grid">
        <form method="post" action="/sim_entry">
          <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
          <label>ID</label><input name="vehicle_id" value="CAR001" size="8">
          <label>Bay</label><select name="bay"><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option></select>
          <button class="btn" type="submit">Simulate Entry</button>
        </form>
        <form method="post" action="/sim_exit">
          <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
          <label>ID</label><input name="vehicle_id" value="CAR001" size="8">
          <button class="btn btn-secondary" type="submit">Simulate Exit Scan</button>
        </form>
      </div>
    </section>
    {% else %}
    <section class="card warn anim-in d3">
      <p style="margin:0;font-size:13px;"><b>Hardware mode active:</b> simulation entry, exit scan, and exit clear controls are disabled. Use physical IR/bay sensors and <code>/scan/entry</code> or <code>/scan/exit</code>.</p>
    </section>
    {% endif %}

    <div id="pending-exit-slot">
      {% if state.pending_exit %}
      <section class="card alert-amber" data-session-id="{{ state.pending_exit.session_id }}">
        <h3>Vehicle Waiting for Payment (PAYMENT_PENDING)</h3>
        <p class="action-text"><b class="px-vehicle">{{ state.pending_exit.vehicle_id }}</b> | Billed Duration: <b class="px-dur">{{ state.pending_exit.duration_str }}</b> | Fee: <b>RM <span class="px-fee">{{ '%.2f'|format(state.pending_exit.fee) }}</span></b></p>
        <div class="action-forms">
          <form method="post" action="/confirm_pay">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.pending_exit.session_id }}">
            <button class="btn btn-amber" type="submit">Confirm Payment (Admin Backup)</button>
          </form>
        </div>
      </section>
      {% endif %}
    </div>

    <div id="exit-authorized-slot">
      {% if state.exit_authorized %}
      <section class="card {{ 'alert-red' if (use_serial and state.exit_authorized.bay not in (1, 2, 3, 4)) else 'alert-purple' }}" data-session-id="{{ state.exit_authorized.session_id }}">
        <h3>Payment Confirmed &mdash; Waiting to Clear Exit (EXIT_AUTHORIZED)</h3>
        <p class="action-text"><b class="ea-vehicle">{{ state.exit_authorized.vehicle_id }}</b> (<span class="ea-bay">Bay {{ state.exit_authorized.bay if state.exit_authorized.bay in (1, 2, 3, 4) else 'MISSING - reconcile manually' }}</span>) | IR2 Cleared: <b class="ea-ir2">{{ 'YES' if state.exit_authorized.ir2_cleared else 'WAITING' }}</b> | Gate ACK: <b class="ea-ack">{{ state.exit_authorized.ack_status }}</b></p>
        <div class="action-forms">
          <form method="post" action="/resend_exit_cmd">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.exit_authorized.session_id }}">
            <button class="btn btn-secondary" type="submit">Resend C:OUT_OK</button>
          </form>
          {% if not use_serial %}
          <form method="post" action="/sim_exit_clear">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.exit_authorized.session_id }}">
            <button class="btn btn-success" type="submit">Vehicle Cleared Exit (Complete Session)</button>
          </form>
          {% else %}
          <form method="post" action="/manual_complete_exit">
            <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
            <input type="hidden" name="session_id" value="{{ state.exit_authorized.session_id }}">
            <label class="checkbox-label"><input type="checkbox" name="confirm_override" value="1" required> Confirm vehicle physically cleared / missing-bay override</label>
            <button class="btn btn-danger" type="submit">Manual Complete Exit</button>
          </form>
          {% endif %}
        </div>
      </section>
      {% endif %}
    </div>

    <section class="card anim-in d4">
      <div class="card-head"><h3>SQLite Database: parking_sessions</h3><span class="card-meta" id="sessions-count">Latest {{ rows|length }} rows</span></div>
      <div class="table-wrap">
        <table data-tbl="sessions">
          <thead><tr><th>ID</th><th>Vehicle</th><th>Bay</th><th>Entry</th><th>Billing Cutoff</th><th>Paid At</th><th>Physical Exit</th><th>Cancelled</th><th>Min (Live / Billed)</th><th>Fee (RM)</th><th>Payment</th><th>Session State</th></tr></thead>
          <tbody id="sessions-tbody">
            {% for r in rows %}
            <tr>
              <td>{{ r.session_id }}</td><td><b>{{ r.vehicle_id }}</b></td>
              <td>{{ r.bay_number if r.bay_number is not none else 'Pending' }}</td>
              <td>{{ r.entry_time }}</td><td>{{ r.billing_time or '-' }}</td><td>{{ r.payment_time or '-' }}</td>
              <td>{{ r.exit_time or '-' }}</td><td>{{ r.cancelled_at or '-' }}</td>
              <td>{% if r.session_status == 'ACTIVE' %}<span class="live-dur" data-entry-ms="{{ r.entry_ms }}">calculating...</span>{% else %}{{ '%.1f'|format(r.duration_minutes) if r.duration_minutes is not none else '-' }}{% endif %}</td>
              <td>{{ '%.2f'|format(r.parking_fee) if r.parking_fee is not none else '-' }}</td>
              <td>{{ r.payment_status }}</td>
              <td><span class="badge st-{{ r.session_status }}">{{ r.session_status }}</span></td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card anim-in d5">
      <div class="card-head"><h3>AI Prediction Log</h3><span class="card-meta">ai_predictions &mdash; 30-min horizon</span></div>
      <div class="table-wrap">
        <table class="ai-table">
          <thead><tr><th>ID</th><th>Time</th><th>Now</th><th>d30</th><th>Hour</th><th>Pred +30m</th><th>Actual +30m</th><th>P(&ge;80%)</th><th>Risk</th></tr></thead>
          <tbody id="ai-tbody">
            {% for a in ai_rows %}
            <tr>
              <td>{{ a.pred_id }}</td><td>{{ a.predicted_at }}</td><td>{{ a.occupied_bays }}/4</td>
              <td>{{ '%+.2f'|format(a.occ_change_30m) if a.occ_change_30m is not none else '-' }}</td>
              <td>{{ ('%.1f'|format(a.effective_hour) + ('*' if a.hour_clamped else '')) if a.effective_hour is not none else '-' }}</td>
              <td>{% if a.pred_bays is not none %}{{ '%.2f'|format(a.pred_bays) }}/4 ({{ '%.1f'|format(a.pred_occ_pct) if a.pred_occ_pct is not none else '-' }}%){% else %}-{% endif %}</td>
              <td>{% if a.actual_bays is not none %}{{ a.actual_bays }}/4 ({{ '%.1f'|format(a.actual_occ_pct) }}%){% else %}-{% endif %}</td>
              <td>{{ ('%.1f'|format(a.prob_full_pct) + '%') if a.prob_full_pct is not none else '-' }}</td><td>{{ a.risk_label }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      <p class="footnote">* Hour clamped to dataset daytime range (08:10-16:04).</p>
    </section>
  </main>

  <script>
    const CSRF_TOKEN = {{ csrf_token|tojson }};
    let serverOffsetMs = {{ server_now_ms }} - Date.now();
    let minPerSec = {{ 6.0 if demo else (1.0 / 60.0) }};
    let pollInFlight = false;
    let adminPollQueued = false;
    let prevBayOcc = ({{ state.bays|tojson }} || []).map(Boolean);
    const CAR_SVG = {{ lambo_svg|tojson }};
    const INITIAL_ROWS = {{ rows|tojson }};
    const INITIAL_PENDING_ENTRY = {{ state.pending_entry|tojson }};
    const INITIAL_PENDING_EXIT = {{ state.pending_exit|tojson }};
    const INITIAL_EXIT_AUTHORIZED = {{ state.exit_authorized|tojson }};
    const trackedSessions = new Map((INITIAL_ROWS || []).map(r => [String(r.session_id), {
      status: String(r.session_status || ""), bay: r.bay_number == null ? null : Number(r.bay_number), vehicle: String(r.vehicle_id || ""), payment: String(r.payment_status || "").toUpperCase()
    }]));
    let vehicleMotionBusy = false;
    let vehicleMotionPhase = "idle";
    let vehicleMotionSessionId = null;
    let vehicleMotionBay = null;
    let hideVehicleAfterMotion = false;
    let lastAdminState = null;
    let queuedMotionCount = 0;
    // Serialize movements so a fast payment/exit click cannot cancel a movement already in progress.
    let vehicleMotionQueue = Promise.resolve();
    function updateDeckHUD(st) {
      const pe = st.pending_entry, px = st.pending_exit, ea = st.exit_authorized;
      const inOpen = Boolean(st.gate_in), inWait = !inOpen && Boolean(st.ir1 || st.entry_scan_requested || pe);
      const outOpen = Boolean(st.gate_out || ea), outStop = !outOpen && Boolean(px || st.exit_scan_requested || st.ir2);
      const setCls = (id, c) => { const el = document.getElementById(id); if (el) el.className = c; };
      const setTxt = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
      setCls("entry-lane", "lane-panel " + (inOpen ? "" : (inWait ? "is-stopped" : "is-idle")));
      setCls("entry-gate-badge", "lane-badge " + (inOpen ? "on" : ""));
      setTxt("entry-gate-badge", inOpen ? "OPEN" : "CLOSED");
      setCls("entry-barrier", "barrier-bar " + (inOpen ? "is-open" : ""));
      setCls("entry-beam", "ir-beam " + (st.ir1 ? "on" : ""));
      setTxt("entry-kiosk-val", inOpen ? "GO" : (st.entry_scan_requested ? "SCAN" : "HOLD"));
      setTxt("entry-kiosk-sub", pe ? (pe.vehicle_id || "PENDING") : (st.ir1 ? "IR1 ACTIVE" : "STANDBY"));
      setCls("exit-lane", "lane-panel " + (px ? "is-stopped" : (outOpen ? "" : "is-idle")));
      setCls("exit-gate-badge", "lane-badge " + (outOpen ? "on" : (px ? "stop" : "")));
      setTxt("exit-gate-badge", outOpen ? "OPEN" : (px ? "LOCKED" : "CLOSED"));
      setCls("exit-barrier", "barrier-bar " + (outOpen ? "is-open" : (px ? "is-locked" : "")));
      setCls("exit-beam", "ir-beam " + ((st.ir2 || px) ? "on" : ""));
      // A single moving sprite is used for transit; occupied bays show their parked SVG only at rest.
      setCls("exit-kiosk", "kiosk-box " + (px ? "is-pending" : (ea ? "is-paid" : "")));
      setTxt("exit-kiosk-val", (px && px.fee !== null && px.fee !== undefined) ? ("RM " + fmt(px.fee, 2)) : (px ? "UNPAID" : (ea ? "PAID" : "READY")));
      setTxt("exit-kiosk-sub", px ? ((px.vehicle_id || "") + " - UNPAID") : (ea ? ((ea.vehicle_id || "") + " - PAID") : "PAY BEFORE EXIT"));
      setCls("drive-strip", "drive-strip road-flow-strip " + (px ? "is-exit" : ((inOpen || outOpen) ? "is-go" : "")));
      setTxt("drive-msg", px ? "STOP AT EXIT KIOSK - PAY FIRST" : (ea ? "EXIT RELEASED - DRIVE OUT" : (inOpen ? "ENTRY GATE OPEN - PROCEED" : ((st.ir2 || st.exit_scan_requested) ? "VEHICLE APPROACHING EXIT - SCAN QR" : "ONE-WAY TRAFFIC CORRIDOR"))));
      const s1 = document.getElementById("seq-1"), s2 = document.getElementById("seq-2"), s3 = document.getElementById("seq-3"), s4 = document.getElementById("seq-4");
      if (s1 && s2 && s3 && s4) {
        s1.className = "seq-step" + ((px || ea) ? " is-done" : ((st.ir2 || st.exit_scan_requested) ? " is-active" : ""));
        s2.className = "seq-step" + (ea ? " is-done" : (px ? " is-active" : ""));
        s3.className = "seq-step" + (ea ? " is-done" : (px ? " is-pay" : ""));
        s4.className = "seq-step" + (ea ? (ea.ir2_cleared ? " is-done" : " is-active") : "");
        const feeSpan = document.getElementById("seq-fee");
        const seq1Note = document.getElementById("seq-1-note");
        const seq3Note = document.getElementById("seq-3-note");
        const seq4Note = document.getElementById("seq-4-note");
        if (feeSpan) feeSpan.textContent = px ? ("PROMPT: RM " + fmt(px.fee, 2)) : (ea ? "PAYMENT CONFIRMED" : "WAITING FOR EXIT SCAN");
        if (seq1Note) seq1Note.textContent = (st.ir2 || st.exit_scan_requested || px || ea) ? "ACTIVE" : "WAITING FOR VEHICLE";
        if (seq3Note) seq3Note.textContent = ea ? "PAID" : (px ? "PENDING" : "AWAITING PAYMENT");
        if (seq4Note) seq4Note.textContent = ea ? (ea.ir2_cleared ? "EXIT CLEARED" : "GATE RELEASED") : "LOCKED";
      }
      const setHud = (id, t, c) => { const el = document.getElementById(id); if (el) { el.textContent = t; el.className = c || ""; } };
      setHud("hud-veh", px ? (px.vehicle_id || "-") : (ea ? (ea.vehicle_id || "-") : (pe ? (pe.vehicle_id || "-") : "STANDBY")), "");
      setHud("hud-pos", px ? "EXIT KIOSK (IR2)" : (ea ? "EXIT RELEASE" : (pe ? "ENTRY GATE (IR1)" : "IDLE DECK")), px ? "warn-t" : (ea ? "ok-t" : ""));
      setHud("hud-mot", px ? "STOPPED (PAY)" : (ea ? "DEPARTING" : (pe ? "WAITING SCAN" : "IDLE")), px ? "err-t" : (ea ? "ok-t" : ""));
      setHud("hud-fee", (px && px.fee !== null && px.fee !== undefined) ? ("RM " + fmt(px.fee, 2)) : (px ? "UNPAID" : (ea ? "PAID" : "-")), px ? "warn-t" : (ea ? "ok-t" : ""));
      setHud("hud-gate", px ? "LOCKED" : ((outOpen || inOpen) ? "OPEN" : "CLOSED"), px ? "err-t" : ((outOpen || inOpen) ? "ok-t" : ""));
      setHud("hud-sens", "IR1:" + (st.ir1 ? "ON" : "OFF") + " / IR2:" + (st.ir2 ? "ON" : "OFF"), (st.ir1 || st.ir2) ? "warn-t" : "");
      setHud("hud-occ", (4 - Number(st.free_slots || 0)) + " / 4 OCC", "");
    }
    const DQ = String.fromCharCode(34), SQ = String.fromCharCode(39);
    const esc = v => String(v == null ? "" : v).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").split(DQ).join("&quot;").split(SQ).join("&#39;");
    const fmt = (v, d) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "-" : Number(v).toFixed(d);
    const fmtS = (v, d) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "-" : ((Number(v) >= 0 ? "+" : "") + Number(v).toFixed(d));
    const hInput = (n, v) => '<input type="hidden" name="' + n + '" value="' + esc(v) + '">';
    const bayOpts = '<option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option>';
    const riskCls = r => {
      const u = String(r || "").toUpperCase();
      if (u.includes("HIGH") || u.includes("FULL")) return "pill pill-risk-high";
      if (u.includes("MED") || u.includes("MOD")) return "pill pill-risk-med";
      if (u.includes("LOW")) return "pill pill-risk-low";
      return "pill";
    };
    function setPill(el, cls, text) {
      el.className = cls;
      el.textContent = "";
      const dot = document.createElement("span");
      dot.className = "pill-dot";
      el.appendChild(dot);
      el.appendChild(document.createTextNode(text));
    }
    function updateGauge(pct, risk) {
      const arc = document.getElementById("gauge-arc"), label = document.getElementById("gauge-pct"), total = 251.33;
      if (pct === null || pct === undefined || !Number.isFinite(Number(pct))) {
        arc.style.strokeDashoffset = String(total); label.textContent = "-"; return;
      }
      const clamped = Math.max(0, Math.min(100, Number(pct)));
      arc.style.strokeDashoffset = String(total * (1 - clamped / 100));
      const u = String(risk || "").toUpperCase();
      let color = "#22c55e";
      if (u.includes("HIGH") || u.includes("FULL") || clamped >= 80) color = "#ef4444";
      else if (u.includes("MED") || u.includes("MOD") || clamped >= 50) color = "#f5b800";
      arc.style.stroke = color;
      arc.style.filter = "drop-shadow(0 0 8px " + color + "66)";
      label.textContent = clamped.toFixed(1) + "%";
    }
    function flashText(el, val) {
      if (el.textContent !== val) {
        el.textContent = val; el.classList.remove("val-flash"); void el.offsetWidth; el.classList.add("val-flash");
      }
    }
    function updateLiveTimers() {
      const nowMs = Date.now() + serverOffsetMs;
      document.querySelectorAll(".live-dur").forEach(el => {
        const ms = Number(el.dataset.entryMs || 0);
        if (!ms) return;
        const mins = Math.max(0, (nowMs - ms) / 1000) * minPerSec;
        el.textContent = mins.toFixed(1) + " (" + String(Math.floor(mins/60)).padStart(2,"0") + ":" + String(Math.floor(mins%60)).padStart(2,"0") + ") live";
      });
    }
    function renderPendingEntry(pe, sec, timedOut) {
      const slot = document.getElementById("pending-entry-slot");
      if (!pe) { slot.innerHTML = ""; return; }
      const cls = (pe.ambiguous || timedOut) ? "card alert-red" : "card alert-green";
      const flags = (pe.ambiguous ? "(MANUAL RECONCILIATION REQUIRED) " : "") + (timedOut ? "(TIMED OUT)" : "");
      const cur = slot.querySelector("section[data-session-id]");
      if (cur && cur.dataset.sessionId === String(pe.session_id)) {
        cur.className = cls; cur.querySelector(".pe-flags").textContent = flags; cur.querySelector(".pe-vehicle").textContent = pe.vehicle_id || "";
        cur.querySelector(".pe-elapsed").textContent = String(sec || 0); cur.querySelector(".pe-ack").textContent = pe.ack_status || ""; return;
      }
      slot.innerHTML = '<section class="' + cls + '" data-session-id="' + esc(pe.session_id) + '">' +
        '<h3>Hardware Entry In Progress <span class="pe-flags">' + esc(flags) + '</span></h3>' +
        '<p class="action-text"><b class="pe-vehicle">' + esc(pe.vehicle_id) + '</b> authorized (<span class="pe-elapsed">' + esc(sec || 0) + '</span> s waiting) | Gate ACK: <b class="pe-ack">' + esc(pe.ack_status) + '</b></p>' +
        '<div class="action-forms">' +
        '<form method="post" action="/assign_pending_bay">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", pe.session_id) + '<label>Manual Bay</label><select name="bay">' + bayOpts + '</select><button class="btn btn-success" type="submit">Assign Bay</button></form>' +
        '<form method="post" action="/cancel_pending_entry">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", pe.session_id) + '<button class="btn btn-danger" type="submit">Cancel Pending Entry</button></form>' +
        '</div></section>';
    }
    function renderPendingExit(px) {
      const slot = document.getElementById("pending-exit-slot");
      if (!px) { slot.innerHTML = ""; return; }
      const cur = slot.querySelector("section[data-session-id]");
      if (cur && cur.dataset.sessionId === String(px.session_id)) {
        cur.querySelector(".px-vehicle").textContent = px.vehicle_id || ""; cur.querySelector(".px-dur").textContent = px.duration_str || ""; cur.querySelector(".px-fee").textContent = fmt(px.fee, 2); return;
      }
      slot.innerHTML = '<section class="card alert-amber" data-session-id="' + esc(px.session_id) + '">' +
        '<h3>Vehicle Waiting for Payment (PAYMENT_PENDING)</h3>' +
        '<p class="action-text"><b class="px-vehicle">' + esc(px.vehicle_id) + '</b> | Billed Duration: <b class="px-dur">' + esc(px.duration_str) + '</b> | Fee: <b>RM <span class="px-fee">' + esc(fmt(px.fee, 2)) + '</span></b></p>' +
        '<div class="action-forms"><form method="post" action="/confirm_pay">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", px.session_id) + '<button class="btn btn-amber" type="submit">Confirm Payment (Admin Backup)</button></form></div></section>';
    }
    function renderExitAuthorized(ea, useSerial) {
      const slot = document.getElementById("exit-authorized-slot");
      if (!ea) { slot.innerHTML = ""; return; }
      const bayNum = Number(ea.bay), bayValid = [1, 2, 3, 4].includes(bayNum);
      const cls = (useSerial && !bayValid) ? "card alert-red" : "card alert-purple";
      const bayLbl = "Bay " + (bayValid ? bayNum : "MISSING - reconcile manually");
      const ir2Txt = ea.ir2_cleared ? "YES" : "WAITING";
      const cur = slot.querySelector("section[data-session-id]");
      if (cur && cur.dataset.sessionId === String(ea.session_id)) {
        cur.className = cls; cur.querySelector(".ea-vehicle").textContent = ea.vehicle_id || ""; cur.querySelector(".ea-bay").textContent = bayLbl; cur.querySelector(".ea-ir2").textContent = ir2Txt; cur.querySelector(".ea-ack").textContent = ea.ack_status || ""; return;
      }
      const clearForm = !useSerial
        ? '<form method="post" action="/sim_exit_clear">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", ea.session_id) + '<button class="btn btn-success" type="submit">Vehicle Cleared Exit (Complete Session)</button></form>'
        : '<form method="post" action="/manual_complete_exit">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", ea.session_id) + '<label class="checkbox-label"><input type="checkbox" name="confirm_override" value="1" required> Confirm vehicle physically cleared / missing-bay override</label><button class="btn btn-danger" type="submit">Manual Complete Exit</button></form>';
      slot.innerHTML = '<section class="' + cls + '" data-session-id="' + esc(ea.session_id) + '">' +
        '<h3>Payment Confirmed &mdash; Waiting to Clear Exit (EXIT_AUTHORIZED)</h3>' +
        '<p class="action-text"><b class="ea-vehicle">' + esc(ea.vehicle_id) + '</b> (<span class="ea-bay">' + esc(bayLbl) + '</span>) | IR2 Cleared: <b class="ea-ir2">' + esc(ir2Txt) + '</b> | Gate ACK: <b class="ea-ack">' + esc(ea.ack_status) + '</b></p>' +
        '<div class="action-forms"><form method="post" action="/resend_exit_cmd">' + hInput("csrf_token", CSRF_TOKEN) + hInput("session_id", ea.session_id) + '<button class="btn btn-secondary" type="submit">Resend C:OUT_OK</button></form>' + clearForm + '</div></section>';
    }
    function mapPointFromElement(el, yRatio = 0.5) {
      const map = document.getElementById("facility-map");
      if (!el || !map) return { x: 0, y: 0 };
      const mr = map.getBoundingClientRect(), r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2 - mr.left, y: r.top + r.height * yRatio - mr.top };
    }
    function roadPointAt(xRatio) {
      const map = document.getElementById("facility-map");
      const road = document.getElementById("road-surface");
      const mr = map.getBoundingClientRect(), rr = road.getBoundingClientRect();
      return { x: rr.left + rr.width * xRatio - mr.left, y: rr.top + rr.height * 0.53 - mr.top };
    }
    function bayPoint(bayNumber) {
      const bay = document.querySelector('.bay[data-bay="' + Number(bayNumber) + '"]');
      return bay ? mapPointFromElement(bay.querySelector(".bay-slot")) : roadPointAt(0.5);
    }
    function gateRoadPoint(gateId, offsetX = 0) {
      const p = mapPointFromElement(document.getElementById(gateId));
      const road = roadPointAt(0.5);
      return { x: p.x + offsetX, y: road.y };
    }
    function setBayCarMoving(bayNumber, moving) {
      const bay = document.querySelector('.bay[data-bay="' + Number(bayNumber) + '"]');
      if (bay) bay.classList.toggle("car-moving", Boolean(moving));
    }

    // The moving SVJ is the only road vehicle. The parked SVG in the bay is hidden
    // while this sprite is travelling, then shown again once the parking manoeuvre ends.
    function setVehicleSprite(point, vehicleId, phase, angle = 90) {
      const sprite = document.getElementById("animated-vehicle");
      const tag = document.getElementById("animated-vehicle-tag");
      if (!sprite) return;
      sprite.style.transition = "none";
      sprite.style.left = "0px";
      sprite.style.top = "0px";
      sprite.style.transform =
        "translate3d(" + point.x + "px," + point.y + "px,0) translate(-50%,-50%) rotate(" + angle + "deg)";
      void sprite.offsetWidth;
      sprite.dataset.phase = phase || "moving";
      sprite.classList.add("is-visible");
      if (tag) tag.textContent = vehicleId || "VEHICLE";
      vehicleMotionPhase = phase || "moving";
    }

    // Composite path engine: straight road segments + explicit 90-degree
    // bay turns. Samples are measured by arc length so the car's speed stays
    // consistent across straight and curved parts of a route.
    const VEHICLE_SPEED_PX_PER_SEC = 165;
    const BEZIER_CIRCLE_K = 0.5522847498;

    function smoothStep01(t) {
      const x = Math.max(0, Math.min(1, t));
      return x * x * (3 - 2 * x);
    }

    function lineSegment(a, b, angleOffset = 0) {
      const dx = b.x - a.x, dy = b.y - a.y;
      return {
        p0: a,
        p1: { x: a.x + dx / 3, y: a.y + dy / 3 },
        p2: { x: a.x + 2 * dx / 3, y: a.y + 2 * dy / 3 },
        p3: b,
        offsetStart: angleOffset,
        offsetEnd: angleOffset
      };
    }

    function cubicSegment(p0, p1, p2, p3, offsetStart = 0, offsetEnd = offsetStart) {
      return { p0, p1, p2, p3, offsetStart, offsetEnd };
    }

    function cubicPoint(segment, t) {
      const u = 1 - t;
      const { p0, p1, p2, p3 } = segment;
      const x = (u*u*u*p0.x) + (3*u*u*t*p1.x) + (3*u*t*t*p2.x) + (t*t*t*p3.x);
      const y = (u*u*u*p0.y) + (3*u*u*t*p1.y) + (3*u*t*t*p2.y) + (t*t*t*p3.y);
      const dx = 3*u*u*(p1.x-p0.x) + 6*u*t*(p2.x-p1.x) + 3*t*t*(p3.x-p2.x);
      const dy = 3*u*u*(p1.y-p0.y) + 6*u*t*(p2.y-p1.y) + 3*t*t*(p3.y-p2.y);
      const baseAngle = Math.atan2(dy, dx) * 180 / Math.PI + 90;
      const offset = segment.offsetStart + (segment.offsetEnd - segment.offsetStart) * smoothStep01(t);
      return { x, y, angle: baseAngle + offset };
    }

    function buildVehiclePath(segments) {
      const samples = [];
      let totalLength = 0;
      let previous = null;
      segments.forEach((segment, segmentIndex) => {
        const roughLength = Math.hypot(segment.p3.x - segment.p0.x, segment.p3.y - segment.p0.y);
        const steps = Math.max(36, Math.min(180, Math.ceil(roughLength / 2.2)));
        for (let i = 0; i <= steps; i++) {
          if (segmentIndex > 0 && i === 0) continue;
          const t = i / steps;
          const point = cubicPoint(segment, t);
          if (previous) totalLength += Math.hypot(point.x - previous.x, point.y - previous.y);
          samples.push({ ...point, distance: totalLength });
          previous = point;
        }
      });
      return { samples, length: totalLength };
    }

    function lerpAngle(a, b, t) {
      const delta = ((b - a + 540) % 360) - 180;
      return a + delta * t;
    }

    function vehiclePointAtDistance(path, distance) {
      const samples = path.samples;
      let low = 1, high = samples.length - 1;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (samples[mid].distance < distance) low = mid + 1;
        else high = mid;
      }
      const b = samples[low], a = samples[low - 1];
      const span = Math.max(0.0001, b.distance - a.distance);
      const ratio = Math.max(0, Math.min(1, (distance - a.distance) / span));
      return {
        x: a.x + (b.x - a.x) * ratio,
        y: a.y + (b.y - a.y) * ratio,
        angle: lerpAngle(a.angle, b.angle, ratio)
      };
    }

    function vehicleTransform(point) {
      return "translate3d(" + point.x.toFixed(2) + "px," + point.y.toFixed(2) + "px,0) translate(-50%,-50%) rotate(" + point.angle.toFixed(2) + "deg)";
    }

    function animateVehiclePath(segments, pixelsPerSecond = VEHICLE_SPEED_PX_PER_SEC) {
      const sprite = document.getElementById("animated-vehicle");
      if (!sprite) return Promise.resolve();
      const path = buildVehiclePath(segments);
      if (path.length < 1 || path.samples.length < 2) return Promise.resolve();

      const duration = Math.max(450, (path.length / pixelsPerSecond) * 1000);
      const first = path.samples[0];
      const last = path.samples[path.samples.length - 1];
      sprite.style.transform = vehicleTransform(first);

      // WAAPI lets the browser's compositor handle transform interpolation.
      // The explicit linear easing prevents the stop-start feel of chained CSS
      // transitions. A requestAnimationFrame fallback covers older browsers.
      if (typeof sprite.animate === "function") {
        const stride = Math.max(1, Math.floor(path.samples.length / 220));
        const keyframes = [];
        for (let i = 0; i < path.samples.length; i += stride) {
          const point = path.samples[i];
          keyframes.push({
            offset: point.distance / path.length,
            transform: vehicleTransform(point)
          });
        }
        if (keyframes[keyframes.length - 1].offset < 1) {
          keyframes.push({ offset: 1, transform: vehicleTransform(last) });
        }
        return new Promise(resolve => {
          const animation = sprite.animate(keyframes, {
            duration,
            easing: "linear",
            fill: "forwards"
          });
          animation.onfinish = () => {
            sprite.style.transform = vehicleTransform(last);
            animation.cancel();
            resolve();
          };
          animation.oncancel = () => resolve();
        });
      }

      const startedAt = performance.now();
      return new Promise(resolve => {
        function tick(now) {
          const progress = Math.min(1, Math.max(0, (now - startedAt) / duration));
          const current = vehiclePointAtDistance(path, path.length * progress);
          sprite.style.transform = vehicleTransform(current);
          if (progress < 1) requestAnimationFrame(tick);
          else resolve();
        }
        requestAnimationFrame(tick);
      });
    }

    function getBayTurnRadius(bayPoint) {
      const map = document.getElementById("facility-map");
      const road = roadPointAt(0.5);
      const verticalGap = Math.max(28, road.y - bayPoint.y);
      const widthLimit = map ? map.clientWidth * 0.065 : 42;
      return Math.max(18, Math.min(42, widthLimit, verticalGap * 0.32));
    }

    function vehicleSpawnPoint() {
      const sprite = document.getElementById("animated-vehicle");
      const width = sprite ? Math.max(34, sprite.getBoundingClientRect().width) : 42;
      return { x: -(width + 18), y: roadPointAt(0.5).y };
    }

    function createEntryRoute(bayNumber) {
      const bay = bayPoint(bayNumber);
      const road = roadPointAt(0.5);
      const radius = getBayTurnRadius(bay);
      const start = vehicleSpawnPoint();
      // Forward-in parking: the SVJ enters from beyond the left edge, follows
      // the centre of the horizontal road, rounds one 90-degree corner, then
      // drives straight up the centreline of the selected bay. Its nose follows
      // the path tangent throughout (east on the road, north in the bay).
      const roadTurn = { x: bay.x - radius, y: road.y };
      const upperTurn = { x: bay.x, y: road.y - radius };
      const k = BEZIER_CIRCLE_K;
      return [
        lineSegment(start, roadTurn, 0),
        cubicSegment(
          roadTurn,
          { x: roadTurn.x + radius * k, y: roadTurn.y },
          { x: upperTurn.x, y: upperTurn.y + radius * k },
          upperTurn,
          0,
          0
        ),
        lineSegment(upperTurn, bay, 0)
      ];
    }

    function createExitToPaymentRoute(bayNumber) {
      const bay = bayPoint(bayNumber);
      const road = roadPointAt(0.5);
      const radius = getBayTurnRadius(bay);
      const verticalJoin = { x: bay.x, y: road.y - radius };
      const roadJoin = { x: bay.x + radius, y: road.y };
      const pay = roadPointAt(0.785);
      const k = BEZIER_CIRCLE_K;
      // The parked SVJ faces the road. It drives straight out of its bay,
      // rounds the corner onto the roadway, then follows the road to the kiosk.
      return [
        lineSegment(bay, verticalJoin, 0),
        cubicSegment(
          verticalJoin,
          { x: verticalJoin.x, y: verticalJoin.y + radius * k },
          { x: roadJoin.x - radius * k, y: roadJoin.y },
          roadJoin,
          0,
          0
        ),
        lineSegment(roadJoin, pay, 0)
      ];
    }

    function hideVehicleSprite() {
      const sprite = document.getElementById("animated-vehicle");
      if (sprite) sprite.classList.remove("is-visible");
      if (vehicleMotionBay) setBayCarMoving(vehicleMotionBay, false);
      vehicleMotionBay = null;
      vehicleMotionSessionId = null;
      vehicleMotionPhase = "idle";
    }

    async function animateVehicleEntry(row) {
      if (vehicleMotionBusy) return;
      vehicleMotionBusy = true;
      const newBay = Number(row.bay_number);
      if (vehicleMotionBay && vehicleMotionBay !== newBay) {
        setBayCarMoving(vehicleMotionBay, false);
      }
      vehicleMotionSessionId = row.session_id;
      vehicleMotionBay = newBay;
      setBayCarMoving(vehicleMotionBay, true);
      const start = vehicleSpawnPoint();
      setVehicleSprite(start, row.vehicle_id, "entering", 90);
      try {
        await animateVehiclePath(createEntryRoute(vehicleMotionBay));
        vehicleMotionPhase = "parked";
      } finally {
        // Show the matching static SVG only after the moving SVJ reaches the
        // selected bay and completes its reverse-parking turn.
        hideVehicleSprite();
        vehicleMotionBusy = false;
        if (hideVehicleAfterMotion) {
          hideVehicleAfterMotion = false;
          hideVehicleSprite();
        }
      }
    }

    function animateVehicleTurnInBay(fromAngle, toAngle, duration = 520) {
      const sprite = document.getElementById("animated-vehicle");
      if (!sprite) return Promise.resolve();
      const bay = bayPoint(vehicleMotionBay);
      const from = vehicleTransform({ x: bay.x, y: bay.y, angle: fromAngle });
      const to = vehicleTransform({ x: bay.x, y: bay.y, angle: toAngle });
      sprite.style.transform = from;
      return new Promise(resolve => {
        const animation = sprite.animate(
          [{ transform: from }, { transform: to }],
          { duration, easing: "ease-in-out", fill: "forwards" }
        );
        animation.onfinish = () => {
          sprite.style.transform = to;
          animation.cancel();
          resolve();
        };
        animation.oncancel = resolve;
      });
    }

    async function animateVehicleToPayment(row) {
      if (vehicleMotionBusy) return;
      vehicleMotionBusy = true;
      vehicleMotionSessionId = row.session_id;
      vehicleMotionBay = Number(row.bay_number);
      setBayCarMoving(vehicleMotionBay, true);
      const start = bayPoint(vehicleMotionBay);
      // The car is parked nose-in. It makes a brief, smooth turn in its bay to
      // face the exit lane before driving down the bay aisle and onto the road.
      setVehicleSprite(start, row.vehicle_id, "turning-out", 0);
      try {
        await animateVehicleTurnInBay(0, 180, 520);
        await animateVehiclePath(createExitToPaymentRoute(vehicleMotionBay));
        const sprite = document.getElementById("animated-vehicle");
        if (sprite) sprite.dataset.phase = "payment";
        vehicleMotionPhase = "payment";
      } finally {
        vehicleMotionBusy = false;
        if (hideVehicleAfterMotion) {
          hideVehicleAfterMotion = false;
          hideVehicleSprite();
        }
      }
    }

    async function animateVehicleAfterPayment(row) {
      // EXIT_AUTHORIZED is only a valid movement trigger after the database has
      // recorded payment_status=PAID. A pending/unpaid checkout must never send
      // the vehicle through the exit gate.
      if (String(row.payment_status || "").toUpperCase() !== "PAID") {
        console.warn("[VEHICLE MOTION] Exit movement blocked: payment is not PAID.");
        vehicleMotionPhase = "payment";
        return;
      }
      if (vehicleMotionBusy) return;
      vehicleMotionBusy = true;
      vehicleMotionSessionId = row.session_id;
      vehicleMotionBay = Number(row.bay_number);
      const sprite = document.getElementById("animated-vehicle");
      const pay = roadPointAt(0.785);
      if (!sprite || !sprite.classList.contains("is-visible")) {
        setBayCarMoving(vehicleMotionBay, true);
        setVehicleSprite(pay, row.vehicle_id, "payment", 90);
      }
      const road = roadPointAt(0.5);
      const exitGate = gateRoadPoint("exit-lane", 0);
      const map = document.getElementById("facility-map");
      const outside = { x: map.clientWidth + 82, y: road.y };
      const segments = [
        lineSegment(pay, { x: exitGate.x + 8, y: road.y }, 0),
        lineSegment({ x: exitGate.x + 8, y: road.y }, outside, 0)
      ];
      try {
        // This is the only route that passes the exit barrier. It can only run
        // after payment_status becomes PAID and the backend authorizes the gate.
        await animateVehiclePath(segments);
        const current = document.getElementById("animated-vehicle");
        if (current) current.dataset.phase = "outside";
        vehicleMotionPhase = "outside";
      } finally {
        vehicleMotionBusy = false;
        if (hideVehicleAfterMotion) {
          hideVehicleAfterMotion = false;
          hideVehicleSprite();
        }
      }
    }

    function initialiseVehicleSprite() {
      // Restored transactions are shown at their current stable checkpoint.
      // We only animate transitions that occur while the page is open.
      const road = roadPointAt(0.5);
      if (INITIAL_PENDING_ENTRY) {
        const gate = gateRoadPoint("entry-lane", 0);
        setVehicleSprite({ x: gate.x - 58, y: road.y }, INITIAL_PENDING_ENTRY.vehicle_id, "entry-wait", 90);
      } else if (INITIAL_PENDING_EXIT) {
        vehicleMotionBay = Number(INITIAL_PENDING_EXIT.bay);
        vehicleMotionSessionId = INITIAL_PENDING_EXIT.session_id;
        setBayCarMoving(vehicleMotionBay, true);
        setVehicleSprite(roadPointAt(0.785), INITIAL_PENDING_EXIT.vehicle_id, "payment", 90);
      } else if (INITIAL_EXIT_AUTHORIZED) {
        vehicleMotionBay = Number(INITIAL_EXIT_AUTHORIZED.bay);
        vehicleMotionSessionId = INITIAL_EXIT_AUTHORIZED.session_id;
        setBayCarMoving(vehicleMotionBay, true);
        const gate = gateRoadPoint("exit-lane", 0);
        setVehicleSprite({ x: gate.x - 90, y: road.y }, INITIAL_EXIT_AUTHORIZED.vehicle_id, "exit-ready", 90);
      }
    }
    function placeSteadyVehicleSprite(st) {
      if (!st || vehicleMotionBusy || queuedMotionCount > 0) return;
      if (st.exit_authorized && vehicleMotionPhase === "outside" &&
          String(vehicleMotionSessionId) === String(st.exit_authorized.session_id)) {
        return;
      }
      if (vehicleMotionBay) setBayCarMoving(vehicleMotionBay, false);
      vehicleMotionBay = null;
      vehicleMotionSessionId = null;
      if (st.pending_entry) {
        setVehicleSprite(gateRoadPoint("entry-lane", -58), st.pending_entry.vehicle_id, "entry-wait", 90);
      } else if (st.pending_exit) {
        vehicleMotionBay = Number(st.pending_exit.bay);
        vehicleMotionSessionId = st.pending_exit.session_id;
        setBayCarMoving(vehicleMotionBay, true);
        setVehicleSprite(roadPointAt(0.785), st.pending_exit.vehicle_id, "payment", 90);
      } else if (st.exit_authorized) {
        vehicleMotionBay = Number(st.exit_authorized.bay);
        vehicleMotionSessionId = st.exit_authorized.session_id;
        setBayCarMoving(vehicleMotionBay, true);
        setVehicleSprite(gateRoadPoint("exit-lane", -90), st.exit_authorized.vehicle_id, "exit-ready", 90);
      } else {
        hideVehicleSprite();
      }
    }

    function enqueueVehicleMotion(kind, row) {
      queuedMotionCount += 1;
      vehicleMotionQueue = vehicleMotionQueue.then(async () => {
        if (kind === "entry") await animateVehicleEntry(row);
        else if (kind === "payment") await animateVehicleToPayment(row);
        else if (kind === "paid") await animateVehicleAfterPayment(row);
        else if (kind === "completed") hideVehicleSprite();
      }).catch(err => {
        console.error("[VEHICLE MOTION] Animation failed:", err);
        vehicleMotionBusy = false;
        hideVehicleSprite();
      }).finally(() => {
        queuedMotionCount = Math.max(0, queuedMotionCount - 1);
        if (queuedMotionCount === 0 && lastAdminState) {
          placeSteadyVehicleSprite(lastAdminState);
        }
      });
    }

    function handleVehicleLifecycle(data) {
      const rows = data.rows || [];
      const transitions = [];
      rows.forEach(row => {
        const key = String(row.session_id);
        const current = {
          status: String(row.session_status || ""),
          bay: row.bay_number == null ? null : Number(row.bay_number),
          vehicle: String(row.vehicle_id || ""),
          payment: String(row.payment_status || "").toUpperCase()
        };
        const previous = trackedSessions.get(key);
        if (current.status === "ACTIVE" && current.bay &&
            (!previous || (previous.status === "ACTIVE" && previous.bay == null))) {
          transitions.push({ kind: "entry", row: row });
        } else if (previous && previous.status === "ACTIVE" && current.status === "PAYMENT_PENDING") {
          transitions.push({ kind: "payment", row: row });
        } else if (previous && previous.status === "PAYMENT_PENDING" && current.status === "EXIT_AUTHORIZED" && current.payment === "PAID") {
          transitions.push({ kind: "paid", row: row });
        } else if (previous && previous.status === "ACTIVE" && current.status === "EXIT_AUTHORIZED" && current.payment === "PAID") {
          transitions.push({ kind: "payment", row: row });
          transitions.push({ kind: "paid", row: row });
        } else if (!previous && current.status === "EXIT_AUTHORIZED" && current.payment === "PAID" && current.bay) {
          transitions.push({ kind: "entry", row: row });
          transitions.push({ kind: "payment", row: row });
          transitions.push({ kind: "paid", row: row });
        } else if (previous && previous.status === "EXIT_AUTHORIZED" && current.status === "COMPLETED") {
          transitions.push({ kind: "completed", row: row });
        }
        trackedSessions.set(key, current);
      });

      transitions.forEach(t => enqueueVehicleMotion(t.kind, t.row));
      if (transitions.length === 0 && queuedMotionCount === 0) {
        placeSteadyVehicleSprite(data.state || {});
      }
    }
    function renderStatus(data) {
      const st = data.state, useSerial = Boolean(data.use_serial);
      lastAdminState = st;
      flashText(document.getElementById("last-event"), st.last_event || "");
      setPill(document.getElementById("risk-pill"), riskCls(st.ai_risk), "AI: " + (st.ai_risk || "-"));
      document.getElementById("mode-pill").textContent = data.demo ? "DEMO (10s = 1hr)" : "REAL TIME";
      document.getElementById("serial-pill").textContent = "Serial: " + (useSerial ? "LIVE" : "SIM");
      document.getElementById("warn-hw-sync").classList.toggle("hidden", !(useSerial && !st.hw_synced));
      document.getElementById("warn-hw-mismatch").classList.toggle("hidden", !st.hw_free_mismatch);
      if (st.hw_free_mismatch) {
        document.getElementById("mismatch-reported").textContent = String(st.hw_free_reported);
        document.getElementById("mismatch-derived").textContent = String(st.free_slots);
      }
      flashText(document.getElementById("free-count-label"), st.free_slots + " / 4 Free");
      const activeByBay = {};
      (data.rows || []).forEach(r => {
        const bn = Number(r.bay_number);
        if (bn >= 1 && bn <= 4 && !activeByBay[bn] && ["ACTIVE","PAYMENT_PENDING","EXIT_AUTHORIZED"].includes(r.session_status)) {
          activeByBay[bn] = String(r.vehicle_id || "");
        }
      });
      const grid = document.getElementById("bays-grid");
      (st.bays || []).forEach((b, i) => {
        const occ = Boolean(b), wasOcc = Boolean(prevBayOcc[i]), vid = occ ? (activeByBay[i + 1] || "") : "";
        let card = grid.querySelector('.bay[data-bay="' + (i + 1) + '"]');
        if (!card || occ !== wasOcc) {
          const tmp = document.createElement("div");
          tmp.innerHTML = '<div class="bay ' + (occ ? ("occ" + (!wasOcc ? " is-entering" : "")) : "free") + '" data-bay="' + (i + 1) + '" data-vehicle-id="' + esc(vid) + '"><div class="bay-led"></div><div class="bay-waves" aria-hidden="true"></div><div class="bay-label">BAY 0' + (i + 1) + '</div><div class="bay-slot">' + (occ ? CAR_SVG : '<div class="open-p">P</div>') + '</div><div class="bay-id">' + esc(vid) + '</div><div class="bay-state">' + (occ ? "OCCUPIED" : "EMPTY") + '</div></div>';
          if (card) card.replaceWith(tmp.firstChild); else grid.appendChild(tmp.firstChild);
        } else {
          const idEl = card.querySelector(".bay-id");
          if (idEl && idEl.textContent !== vid) idEl.textContent = vid;
          card.dataset.vehicleId = vid;
        }
      });
      prevBayOcc = (st.bays || []).map(Boolean);
      document.getElementById("chip-gate-in").classList.toggle("active", Boolean(st.gate_in));
      document.getElementById("val-gate-in").textContent = st.gate_in ? "OPEN" : "CLOSED";
      document.getElementById("chip-gate-out").classList.toggle("active", Boolean(st.gate_out));
      document.getElementById("val-gate-out").textContent = st.gate_out ? "OPEN" : "CLOSED";
      document.getElementById("chip-ir1").classList.toggle("active", Boolean(st.ir1));
      document.getElementById("val-ir1").textContent = st.ir1 ? "DETECTED" : "CLEAR";
      document.getElementById("chip-ir2").classList.toggle("active", Boolean(st.ir2));
      document.getElementById("val-ir2").textContent = st.ir2 ? "DETECTED" : "CLEAR";
      document.getElementById("chip-scan-in").classList.toggle("hidden", !st.entry_scan_requested);
      document.getElementById("chip-scan-out").classList.toggle("hidden", !st.exit_scan_requested);
      const aiHead = (st.pred_bays !== null && st.pred_bays !== undefined)
        ? '<b>' + fmt(st.pred_bays,2) + ' / 4 bays</b> (' + fmt(st.pred_occ_pct,1) + '%) | <b>P(&ge;80% Full):</b> ' + fmt(st.fullness_prob,1) + '% | <b>Risk:</b> ' + esc(st.ai_risk)
        : esc(st.ai_risk);
      document.getElementById("ai-box").innerHTML = '<div><b>30-Min AI Forecast:</b> ' + aiHead + '</div><div>' + esc(st.ai_debug || "") + '</div>' + (st.ai_clamped_note ? '<div class="ai-clamped">' + esc(st.ai_clamped_note) + '</div>' : "");
      updateGauge(st.pred_occ_pct, st.ai_risk);
      renderPendingEntry(st.pending_entry, st.pending_entry_elapsed_sec, st.pending_entry_timed_out);
      renderPendingExit(st.pending_exit);
      renderExitAuthorized(st.exit_authorized, useSerial);
      updateDeckHUD(st);
      const rows = data.rows || [];
      document.getElementById("sessions-count").textContent = "Latest " + rows.length + " rows";
      document.getElementById("sessions-tbody").innerHTML = rows.map(r => {
        const bayTxt = (r.bay_number !== null && r.bay_number !== undefined) ? String(r.bay_number) : "Pending";
        const dur = r.session_status === "ACTIVE" ? '<span class="live-dur" data-entry-ms="' + Number(r.entry_ms || 0) + '">calculating...</span>' : fmt(r.duration_minutes, 1);
        const stCls = "badge st-" + String(r.session_status || "").replace(/[^A-Z0-9_]/g, "");
        return "<tr><td>" + esc(r.session_id) + "</td><td><b>" + esc(r.vehicle_id) + "</b></td><td>" + esc(bayTxt) + "</td><td>" + esc(r.entry_time) + "</td><td>" + esc(r.billing_time || "-") + "</td><td>" + esc(r.payment_time || "-") + "</td><td>" + esc(r.exit_time || "-") + "</td><td>" + esc(r.cancelled_at || "-") + "</td><td>" + dur + "</td><td>" + fmt(r.parking_fee, 2) + "</td><td>" + esc(r.payment_status) + '</td><td><span class="' + stCls + '">' + esc(r.session_status) + "</span></td></tr>";
      }).join("");
      document.getElementById("ai-tbody").innerHTML = (data.ai_rows || []).map(a => {
        const act = (a.actual_bays !== null && a.actual_bays !== undefined) ? esc(a.actual_bays) + "/4 (" + fmt(a.actual_occ_pct, 1) + "%)" : "-";
        return "<tr><td>" + esc(a.pred_id) + "</td><td>" + esc(a.predicted_at) + "</td><td>" + esc(a.occupied_bays) + "/4</td><td>" + fmtS(a.occ_change_30m, 2) + "</td><td>" + fmt(a.effective_hour, 1) + (a.hour_clamped ? "*" : "") + "</td><td>" + fmt(a.pred_bays, 2) + "/4 (" + fmt(a.pred_occ_pct, 1) + "%)</td><td>" + act + "</td><td>" + fmt(a.prob_full_pct, 1) + "%</td><td>" + esc(a.risk_label) + "</td></tr>";
      }).join("");
      handleVehicleLifecycle(data);
    }
    let adminStateEpoch = 0;

    function applyAdminPayload(data) {
      serverOffsetMs = Number(data.server_now_ms || Date.now()) - Date.now();
      minPerSec = data.demo ? 6.0 : (1.0 / 60.0);
      renderStatus(data);
      updateLiveTimers();
      setPill(document.getElementById("live-pill"), "pill pill-live", "Live");
    }

    async function pollAdminStatus() {
      if (pollInFlight || document.hidden) return;
      pollInFlight = true;
      const reqEpoch = adminStateEpoch;
      const pill = document.getElementById("live-pill");
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 7000);
      try {
        const res = await fetch("/api/admin/status", {
          credentials: "same-origin", cache: "no-store", signal: controller.signal
        });
        const ct = (res.headers.get("content-type") || "").toLowerCase();
        if (res.redirected || res.status === 401 || !ct.includes("application/json")) {
          window.location.href = "/admin/login";
          return;
        }
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        if (reqEpoch !== adminStateEpoch) return;
        applyAdminPayload(data);
      } catch (e) {
        if (reqEpoch === adminStateEpoch) setPill(pill, "pill pill-err", "Reconnecting...");
      } finally {
        window.clearTimeout(timer);
        pollInFlight = false;
      }
    }

    // Apply the JSON snapshot returned by the POST; no follow-up status request is needed.
    document.addEventListener("submit", async event => {
      const form = event.target;
      if (!(form instanceof HTMLFormElement)) return;
      if (String(form.method || "GET").toUpperCase() !== "POST") return;
      const actionUrl = new URL(form.action || window.location.href, window.location.href);
      if (actionUrl.origin !== window.location.origin) return;
      if (actionUrl.pathname === "/admin/logout" || form.dataset.noAjax === "true") return;
      event.preventDefault();
      if (form.dataset.submitting === "true") return;
      form.dataset.submitting = "true";
      const buttons = Array.from(form.querySelectorAll('button[type="submit"],input[type="submit"]'));
      const oldLabels = buttons.map(button => button.tagName === "BUTTON" ? button.textContent : button.value);
      buttons.forEach(button => { button.disabled = true; });
      const eventEl = document.getElementById("last-event");
      try {
        const response = await fetch(actionUrl.href, {
          method: "POST", body: new FormData(form), credentials: "same-origin",
          cache: "no-store", redirect: "follow",
          headers: { "X-Requested-With": "XMLHttpRequest", "Accept": "application/json" }
        });
        if (response.redirected && response.url.includes("/admin/login")) {
          window.location.assign(response.url);
          return;
        }
        if (!response.ok) {
          const message = (await response.text()).replace(/\\s+/g, " ").slice(0, 240);
          if (eventEl) eventEl.textContent = "Action failed (HTTP " + response.status + "): " + message;
          return;
        }
        const ct = (response.headers.get("content-type") || "").toLowerCase();
        if (ct.includes("application/json")) {
          const data = await response.json();
          adminStateEpoch += 1;
          applyAdminPayload(data);
        } else {
          await pollAdminStatus();
        }
      } catch (error) {
        if (eventEl) eventEl.textContent = "Action request failed: " + (error && error.message ? error.message : String(error));
      } finally {
        form.dataset.submitting = "false";
        buttons.forEach((button, index) => {
          button.disabled = false;
          if (button.tagName === "BUTTON") button.textContent = oldLabels[index];
          else button.value = oldLabels[index];
        });
      }
    });

    document.addEventListener("DOMContentLoaded", () => {
      updateGauge({{ state.pred_occ_pct|tojson }}, {{ state.ai_risk|tojson }});
      initialiseVehicleSprite();
      updateLiveTimers();
      setInterval(updateLiveTimers, 1000);
      setInterval(pollAdminStatus, 4000);
      document.addEventListener("visibilitychange", () => { if (!document.hidden) pollAdminStatus(); });
    });
  </script>
</body>
</html>
"""

DRIVER_HOME_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="theme-patch" content="stage5-obsidian-gold">
  <title>Smart Parking | Live Bay Availability</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root{
      --bg:#090b0f;
      --bg-2:#10141c;
      --card:#141923;
      --card-hi:#19202d;
      --border:rgba(255,255,255,0.09);
      --border-strong:rgba(245,184,0,0.42);
      --gold:#f5b800;
      --gold-hi:#ffd23f;
      --gold-dim:rgba(245,184,0,0.14);
      --text:#f4f7fb;
      --muted:#95a2b8;
      --green:#22c55e;
      --green-soft:rgba(34,197,94,0.14);
      --green-border:rgba(34,197,94,0.45);
      --red:#ef4444;
      --red-soft:rgba(239,68,68,0.14);
      --red-border:rgba(239,68,68,0.45);
      --amber:#f59e0b;
      --amber-soft:rgba(245,158,11,0.15);
      --amber-border:rgba(245,158,11,0.45);
      --purple:#a855f7;
      --blue:#3b82f6;
      --font-display:"Barlow Condensed","Barlow","Segoe UI",Arial,sans-serif;
      --font-body:"Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
      --font-mono:"JetBrains Mono","Cascadia Mono",Consolas,monospace;
    }
    *{box-sizing:border-box;}
    html{scroll-behavior:smooth;}
    body{
      margin:0;
      min-height:100vh;
      font-family:var(--font-body);
      color:var(--text);
      line-height:1.45;
      background-color:var(--bg);
      background-image:
        radial-gradient(ellipse 90% 45% at 50% -10%, rgba(245,184,0,0.13), transparent 65%),
        radial-gradient(ellipse 55% 40% at 92% 18%, rgba(56,189,248,0.06), transparent 60%),
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
      background-size:100% 100%, 100% 100%, 44px 44px, 44px 44px;
      background-attachment:fixed;
    }
    @keyframes fadeUp{
      from{opacity:0;transform:translateY(14px);}
      to{opacity:1;transform:translateY(0);}
    }
    @keyframes pulseRing{
      0%{transform:scale(0.85);opacity:0.9;}
      70%{transform:scale(2.15);opacity:0;}
      100%{transform:scale(2.15);opacity:0;}
    }
    @keyframes beamSweep{
      0%{transform:translateX(-120%) skewX(-22deg);}
      100%{transform:translateX(220%) skewX(-22deg);}
    }
    @keyframes valuePop{
      0%{color:var(--gold-hi);text-shadow:0 0 14px rgba(245,184,0,0.55);}
      100%{color:var(--text);text-shadow:none;}
    }
    @keyframes subtleFloat{
      0%,100%{transform:translateY(0);}
      50%{transform:translateY(-2px);}
    }
    /* Sticky Obsidian Glass Navbar */
    .topbar{
      position:sticky;
      top:0;
      z-index:40;
      background:rgba(10,12,16,0.82);
      backdrop-filter:blur(14px);
      -webkit-backdrop-filter:blur(14px);
      border-bottom:1px solid rgba(255,255,255,0.08);
      padding:12px 16px;
    }
    .topbar::after{
      content:"";
      position:absolute;
      left:0;right:0;bottom:-1px;height:1px;
      background:linear-gradient(90deg,transparent 0%,rgba(245,184,0,0.55) 50%,transparent 100%);
      opacity:0.65;
    }
    .topbar-inner{
      max-width:1120px;margin:0 auto;
      display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
    }
    .brand{display:flex;align-items:center;gap:11px;text-decoration:none;color:var(--text);}
    .logo-mark{
      width:36px;height:36px;border-radius:8px;
      background:linear-gradient(145deg,#ffd23f 0%,#f5b800 55%,#d49b00 100%);
      color:#0b0d11;
      font-family:var(--font-display);
      font-weight:800;font-size:23px;line-height:1;
      display:flex;align-items:center;justify-content:center;
      box-shadow:0 0 0 1px rgba(255,255,255,0.2) inset, 0 4px 16px rgba(245,184,0,0.28);
      flex:0 0 auto;
    }
    .brand-text h1{
      margin:0;
      font-family:var(--font-display);
      font-size:21px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;line-height:1.05;
    }
    .brand-sub{
      font-size:11px;font-weight:600;color:var(--gold);letter-spacing:1.5px;text-transform:uppercase;
    }
    .nav{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
    .nav a{
      position:relative;
      color:#c5cfdf;text-decoration:none;
      font-size:13.5px;font-weight:600;letter-spacing:0.3px;
      padding:8px 12px;border-radius:8px;
      border:1px solid transparent;white-space:nowrap;
      transition:color .18s ease, background .18s ease, border-color .18s ease, transform .18s ease;
    }
    .nav a:hover{color:#fff;background:rgba(255,255,255,0.06);}
    .nav a.active{
      color:var(--gold-hi);
      background:rgba(245,184,0,0.10);
      border-color:rgba(245,184,0,0.32);
    }
    .nav a.nav-admin{
      background:var(--gold);color:#0b0d11;font-weight:700;border-color:var(--gold);
      padding:8px 14px;
      box-shadow:0 2px 12px rgba(245,184,0,0.25);
    }
    .nav a.nav-admin:hover{background:var(--gold-hi);color:#0b0d11;transform:translateY(-1px);}
    .wrap{max-width:1120px;margin:22px auto 40px;padding:0 16px;}
    .wrap-narrow{max-width:680px;}
    .anim-in{opacity:0;animation:fadeUp .52s cubic-bezier(.22,1,.36,1) forwards;}
    .delay-1{animation-delay:.06s;}
    .delay-2{animation-delay:.13s;}
    .delay-3{animation-delay:.20s;}
    .delay-4{animation-delay:.27s;}
    /* Cards */
    .card{
      position:relative;
      background:linear-gradient(180deg,rgba(24,30,42,0.94) 0%,rgba(16,20,28,0.96) 100%);
      border:1px solid var(--border);
      border-radius:16px;
      padding:20px;
      margin-bottom:16px;
      box-shadow:0 14px 36px rgba(0,0,0,0.42), 0 1px 0 rgba(255,255,255,0.05) inset;
      transition:border-color .22s ease, transform .22s ease;
    }
    .card:hover{border-color:rgba(255,255,255,0.16);}
    .card-head{
      display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;
      margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,0.07);
    }
    .card h3{
      margin:0;
      font-family:var(--font-display);
      font-size:19px;font-weight:700;letter-spacing:0.8px;text-transform:uppercase;color:#fff;
      display:flex;align-items:center;gap:8px;
    }
    .card h3::before{
      content:"";width:4px;height:16px;border-radius:2px;background:var(--gold);
      box-shadow:0 0 10px rgba(245,184,0,0.45);
    }
    .muted{color:var(--muted);font-size:13.5px;margin:10px 0 0;}
    /* Pills with Live Beacon */
    .pill{
      display:inline-flex;align-items:center;gap:7px;
      padding:5px 11px;border-radius:999px;
      font-size:11.5px;font-weight:700;letter-spacing:0.55px;text-transform:uppercase;
      background:rgba(255,255,255,0.06);color:#dce3ee;border:1px solid rgba(255,255,255,0.10);
      white-space:nowrap;
    }
    .pill-dot{
      position:relative;width:8px;height:8px;border-radius:50%;background:currentColor;flex:0 0 auto;
    }
    .pill-live{background:var(--green-soft);color:#4ade80;border-color:var(--green-border);}
    .pill-live .pill-dot::after{
      content:"";position:absolute;inset:0;border-radius:50%;background:currentColor;
      animation:pulseRing 1.9s cubic-bezier(.2,.8,.3,1) infinite;
    }
    .pill-low{background:var(--green-soft);color:#4ade80;border-color:var(--green-border);}
    .pill-med{background:var(--amber-soft);color:#fbbf24;border-color:var(--amber-border);}
    .pill-high,.pill-err{background:var(--red-soft);color:#f87171;border-color:var(--red-border);}
    .pill-gold{background:var(--gold-dim);color:var(--gold-hi);border-color:var(--border-strong);}
    /* Tactile Buttons */
    .btn{
      position:relative;overflow:hidden;
      display:inline-flex;align-items:center;justify-content:center;gap:8px;
      padding:12px 20px;border:0;border-radius:10px;
      background:linear-gradient(135deg,#ffd23f 0%,#f5b800 55%,#e0a400 100%);
      color:#0a0c10;font-family:var(--font-body);font-size:14.5px;font-weight:700;
      letter-spacing:0.35px;text-decoration:none;cursor:pointer;min-height:46px;white-space:nowrap;
      box-shadow:0 6px 20px rgba(245,184,0,0.22), 0 1px 0 rgba(255,255,255,0.45) inset;
      transition:transform .16s ease, box-shadow .2s ease, filter .2s ease;
    }
    .btn::after{
      content:"";position:absolute;top:0;bottom:0;left:0;width:45%;
      background:linear-gradient(90deg,transparent,rgba(255,255,255,0.45),transparent);
      transform:translateX(-160%) skewX(-22deg);
    }
    .btn:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(245,184,0,0.34);filter:brightness(1.05);}
    .btn:hover::after{animation:beamSweep .72s ease;}
    .btn:active{transform:translateY(0) scale(0.985);}
    .btn-ghost{
      background:rgba(255,255,255,0.06);color:#f1f5f9;
      border:1px solid rgba(255,255,255,0.16);
      box-shadow:none;
    }
    .btn-ghost::after{display:none;}
    .btn-ghost:hover{background:rgba(255,255,255,0.12);border-color:rgba(245,184,0,0.45);color:var(--gold-hi);box-shadow:none;}
    .btn-success{
      background:linear-gradient(135deg,#34d399 0%,#16a34a 100%);
      color:#04150a;
      box-shadow:0 6px 20px rgba(34,197,94,0.24), 0 1px 0 rgba(255,255,255,0.35) inset;
    }
    .btn-success:hover{box-shadow:0 10px 26px rgba(34,197,94,0.36);}
    .btn-row{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px;}
    /* Inputs */
    select,input{
      font-family:var(--font-body);font-size:16px;padding:12px 14px;border-radius:10px;
      border:1px solid rgba(255,255,255,0.14);background:#0c0f15;color:#fff;width:100%;min-height:46px;
      transition:border-color .18s ease, box-shadow .18s ease;
    }
    select option{background:#12161f;color:#fff;}
    input::placeholder{color:#66758c;}
    select:focus,input:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(245,184,0,0.20);}
    label{display:block;font-size:12px;font-weight:700;color:var(--gold);letter-spacing:0.9px;text-transform:uppercase;margin:0 0 7px;}
    .val-flash{animation:valuePop .65s ease;}
    .hazard-line{
      height:4px;width:100%;border-radius:2px;margin-top:10px;opacity:0.75;
      background:repeating-linear-gradient(-45deg,#f5b800,#f5b800 8px,#0a0c10 8px,#0a0c10 16px);
    }
    @media(max-width:640px){
      .wrap{padding:0 10px;margin-top:14px;}
      .card{padding:15px;}
      .nav a{font-size:12.5px;padding:6px 9px;}
      .nav a.nav-admin{padding:6px 11px;}
      .brand-text h1{font-size:18px;}
    }
    @media(prefers-reduced-motion:reduce){
      *,*::before,*::after{animation-duration:0.01ms !important;animation-iteration-count:1 !important;transition-duration:0.01ms !important;}
    }
    .hero{
      position:relative;overflow:hidden;
      border-radius:18px;
      padding:28px 26px 24px;
      margin-bottom:18px;
      border:1px solid rgba(255,255,255,0.10);
      background:
        radial-gradient(ellipse 75% 110% at 88% 20%, rgba(245,184,0,0.16), transparent 62%),
        linear-gradient(125deg, #0b0e14 0%, #141a24 55%, #0c0f15 100%);
      box-shadow:0 20px 50px rgba(0,0,0,0.52);
    }
    .hero::before{
      content:"";position:absolute;inset:0;pointer-events:none;
      background:linear-gradient(110deg,transparent 25%,rgba(255,255,255,0.04) 48%,transparent 65%);
      animation:beamSweep 11s ease-in-out infinite;
    }
    .hero-grid{
      position:relative;z-index:1;
      display:flex;align-items:flex-end;justify-content:space-between;gap:20px;flex-wrap:wrap;
    }
    .eyebrow{
      display:inline-flex;align-items:center;gap:8px;
      font-size:11.5px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;
      color:var(--gold);margin-bottom:8px;
    }
    .hero h2{
      margin:0;
      font-family:var(--font-display);
      font-size:clamp(30px,5vw,46px);font-weight:800;line-height:0.98;letter-spacing:0.6px;text-transform:uppercase;color:#fff;
    }
    .hero h2 span{color:var(--gold);}
    .hero p{margin:10px 0 0;color:#b8c4d9;font-size:14.5px;max-width:540px;}
    .strip{
      display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;
      margin-top:20px;padding:12px;border-radius:14px;
      background:rgba(9,11,16,0.72);
      border:1px solid rgba(255,255,255,0.10);
      backdrop-filter:blur(10px);
    }
    .strip-item{padding:6px 10px;border-right:1px solid rgba(255,255,255,0.08);}
    .strip-item:last-child{border-right:0;}
    .strip-label{font-size:11px;font-weight:700;letter-spacing:1.1px;text-transform:uppercase;color:var(--gold);}
    .strip-val{
      display:block;margin-top:3px;
      font-family:var(--font-display);font-size:26px;font-weight:800;letter-spacing:0.4px;color:#fff;
      line-height:1.1;word-break:break-word;
    }
    .strip-val.sm{font-size:20px;}
    .bays{position:relative;isolation:isolate;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;}
    .bay{
      position:relative;overflow:hidden;
      padding:16px 12px 14px;
      border-radius:12px;
      min-height:178px;
      display:flex;flex-direction:column;align-items:center;justify-content:space-between;
      text-align:center;
      background:linear-gradient(180deg,#151a24 0%,#0e1218 100%);
      border:1px solid rgba(255,255,255,0.12);
      transition:transform .24s cubic-bezier(.22,1,.36,1), border-color .24s ease, box-shadow .24s ease;
    }
    .bay:hover{transform:translateY(-4px);}
    .bay::before{
      content:"";position:absolute;inset:10px 8px 8px 8px;
      border-left:2px dashed rgba(255,255,255,0.16);
      border-right:2px dashed rgba(255,255,255,0.16);
      border-top:2px solid rgba(255,255,255,0.16);
      border-radius:6px 6px 0 0;
      pointer-events:none;
    }
    .bay-led{
      position:relative;z-index:2;
      width:54%;height:5px;border-radius:999px;margin-bottom:4px;
      transition:background .3s ease, box-shadow .3s ease;
    }
    .bay.free{border-color:var(--green-border);box-shadow:0 10px 26px rgba(0,0,0,0.4), 0 0 0 1px rgba(34,197,94,0.08) inset;}
    .bay.free .bay-led{background:#22c55e;box-shadow:0 0 14px #22c55e, 0 0 28px rgba(34,197,94,0.5);}
    .bay.free:hover{box-shadow:0 16px 32px rgba(0,0,0,0.5), 0 0 24px rgba(34,197,94,0.18);}
    .bay.occ{border-color:var(--red-border);box-shadow:0 10px 26px rgba(0,0,0,0.45), 0 0 0 1px rgba(239,68,68,0.10) inset;}
    .bay.occ .bay-led{background:#ef4444;box-shadow:0 0 14px #ef4444, 0 0 28px rgba(239,68,68,0.5);}
    .bay-num{
      position:relative;z-index:2;
      font-family:var(--font-mono);font-size:12px;font-weight:700;letter-spacing:1.4px;color:var(--muted);
    }
    .bay-slot{
      position:relative;z-index:2;
      height:82px;display:flex;align-items:center;justify-content:center;width:100%;
    }
    @keyframes parkIn{
      from{opacity:0;transform:translateY(26px) scale(0.92);}
      to{opacity:1;transform:translateY(0) scale(1);}
    }
    .car-svg{
      width:52px;height:80px;
      animation:parkIn .48s cubic-bezier(.22,1,.36,1) forwards;
      filter:drop-shadow(0 8px 10px rgba(0,0,0,0.6));
    }
    /* Driver Portal uses the same orange SVJ artwork as the Admin map. */
    .bay .svj-svg{width:42px;height:84px;animation:none;transform:rotate(0deg);transform-origin:50% 50%;}
    .bay .bay-slot{overflow:visible;}
    .bay.is-arriving .bay-slot>.svj-svg,.bay.is-departing .bay-slot>.svj-svg{visibility:hidden;}
    .bay-motion-car{position:absolute;left:50%;top:50%;width:42px;height:84px;z-index:8;pointer-events:none;filter:drop-shadow(0 8px 10px rgba(0,0,0,.6));will-change:transform,opacity;}
    .bay-motion-car svg{display:block;width:100%;height:100%;}
    .bay-motion-car .svj-svg{transform:none;animation:none;}
    .bay.is-arriving .bay-state{animation:valuePop .6s ease-out;}
    @media(max-width:640px){.bay .svj-svg,.bay-motion-car{width:34px;height:68px;}}
    .open-p{
      width:48px;height:48px;border-radius:12px;
      border:1.5px dashed rgba(34,197,94,0.55);
      background:rgba(34,197,94,0.08);
      color:#4ade80;
      font-family:var(--font-display);font-size:28px;font-weight:800;
      display:flex;align-items:center;justify-content:center;
      animation:subtleFloat 2.8s ease-in-out infinite;
    }
    .bay-state{
      position:relative;z-index:2;
      font-family:var(--font-display);font-size:16px;font-weight:800;letter-spacing:1px;text-transform:uppercase;
      padding:3px 12px;border-radius:999px;
    }
    .bay.free .bay-state{color:#4ade80;background:var(--green-soft);}
    .bay.occ .bay-state{color:#f87171;background:var(--red-soft);}
    .bay-id{position:relative;z-index:2;font-family:var(--font-mono);font-size:10px;font-weight:700;color:#fbbf24;letter-spacing:.45px;min-height:14px;}
    .hero-copy{flex:1 1 320px;min-width:0;}
    .bay-loading{grid-column:1 / -1;min-height:110px;justify-content:center;color:var(--muted);font-weight:600;}
    .bay-loading::before{display:none;}
    .ai-layout{display:grid;grid-template-columns:230px 1fr;gap:20px;align-items:center;}
    .gauge-box{
      position:relative;display:flex;flex-direction:column;align-items:center;justify-content:center;
      padding:14px 12px 10px;border-radius:14px;
      background:#0c0f15;border:1px solid rgba(255,255,255,0.08);
    }
    .gauge-svg{width:190px;height:118px;overflow:visible;}
    .gauge-track{fill:none;stroke:rgba(255,255,255,0.10);stroke-width:13;stroke-linecap:round;}
    .gauge-arc{
      fill:none;stroke:var(--gold);stroke-width:13;stroke-linecap:round;
      stroke-dasharray:251.33;stroke-dashoffset:251.33;
      transition:stroke-dashoffset .85s cubic-bezier(.22,1,.36,1), stroke .4s ease;
      filter:drop-shadow(0 0 8px rgba(245,184,0,0.4));
    }
    .gauge-readout{position:absolute;bottom:24px;left:0;right:0;text-align:center;}
    .gauge-pct{font-family:var(--font-display);font-size:32px;font-weight:800;line-height:1;color:#fff;}
    .gauge-cap{font-size:10.5px;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-top:2px;font-weight:700;}
    .metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;}
    .metric{
      background:#0d1118;border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:14px;
      transition:border-color .2s ease;
    }
    .metric:hover{border-color:rgba(245,184,0,0.32);}
    .metric-label{font-size:11.5px;font-weight:700;letter-spacing:0.8px;text-transform:uppercase;color:var(--muted);}
    .metric strong{
      display:block;font-family:var(--font-display);font-size:24px;font-weight:800;
      color:#fff;margin-top:6px;letter-spacing:0.3px;word-break:break-word;
    }
    .metric strong.risk-low{color:#4ade80;}
    .metric strong.risk-med{color:#fbbf24;}
    .metric strong.risk-high{color:#f87171;}
       /* Interactive cyber-valet mascot: APEX-4 */
    @keyframes apexHover{0%,100%{transform:translateY(0);}50%{transform:translateY(-6px);}}
    @keyframes apexThruster{0%,100%{opacity:.55;transform:scaleX(.92);}50%{opacity:1;transform:scaleX(1.08);}}
    @keyframes apexOrbit{from{stroke-dashoffset:0;}to{stroke-dashoffset:-64;}}
    @keyframes apexScan{0%{transform:translateY(0);opacity:0;}20%{opacity:.65;}80%{opacity:.65;}100%{transform:translateY(28px);opacity:0;}}
    @keyframes apexBounce{0%{transform:scale(1) translateY(0) rotate(0deg);}25%{transform:scale(1.08,.92) translateY(4px) rotate(-3deg);}55%{transform:scale(.96,1.06) translateY(-10px) rotate(3deg);}80%{transform:scale(1.02,.98) translateY(-2px) rotate(-1deg);}100%{transform:scale(1) translateY(0) rotate(0deg);}}
    @keyframes apexSonar{0%{transform:scale(.68);opacity:.85;}100%{transform:scale(1.48);opacity:0;}}
    @keyframes apexSpark{0%{transform:translate(0,0) scale(1);opacity:1;}100%{transform:translate(var(--sx),var(--sy)) scale(0);opacity:0;}}
    @keyframes apexBeacon{0%,100%{opacity:1;}50%{opacity:.35;}}
    .mascot-widget{
      --mc-accent:#4ade80;--mc-glow:rgba(74,222,128,.28);--mc-soft:rgba(74,222,128,.11);
      position:relative;z-index:1;display:flex;align-items:center;gap:14px;
      width:min(100%,410px);flex:0 0 auto;padding:13px 15px 12px;border-radius:18px;
      background:linear-gradient(145deg,rgba(10,14,22,.94),rgba(20,26,38,.92));
      border:1px solid rgba(245,184,0,.32);
      box-shadow:0 16px 38px rgba(0,0,0,.44),0 0 28px var(--mc-glow) inset;
      transition:border-color .35s ease,box-shadow .35s ease;overflow:hidden;
    }
    .mascot-widget::before{content:"";position:absolute;top:0;left:0;width:12px;height:12px;border-top:2px solid var(--gold);border-left:2px solid var(--gold);border-radius:18px 0 0 0;opacity:.75;pointer-events:none;}
    .mascot-widget::after{content:"";position:absolute;bottom:0;right:0;width:12px;height:12px;border-bottom:2px solid var(--gold);border-right:2px solid var(--gold);border-radius:0 0 18px 0;opacity:.75;pointer-events:none;}
    .mascot-widget.mood-chill{--mc-accent:#4ade80;--mc-glow:rgba(34,197,94,.20);--mc-soft:rgba(34,197,94,.12);}
    .mascot-widget.mood-scan{--mc-accent:#ffd23f;--mc-glow:rgba(245,184,0,.22);--mc-soft:rgba(245,184,0,.12);}
    .mascot-widget.mood-warn{--mc-accent:#fbbf24;--mc-glow:rgba(245,158,11,.24);--mc-soft:rgba(245,158,11,.13);}
    .mascot-widget.mood-alert{--mc-accent:#f87171;--mc-glow:rgba(239,68,68,.28);--mc-soft:rgba(239,68,68,.16);border-color:rgba(239,68,68,.55);}
    .mascot-widget.mood-tech{--mc-accent:#38bdf8;--mc-glow:rgba(56,189,248,.22);--mc-soft:rgba(56,189,248,.12);}
    .mascot-tap{
      position:relative;flex:0 0 112px;width:112px;height:122px;padding:0;border:0;border-radius:16px;
      background:radial-gradient(circle at 50% 44%,var(--mc-soft),rgba(9,12,18,.2) 66%,transparent 74%);
      cursor:pointer;display:flex;align-items:center;justify-content:center;flex-direction:column;
      transition:transform .2s ease,filter .2s ease;overflow:visible;
    }
    .mascot-tap:hover{transform:translateY(-2px);filter:brightness(1.08);}
    .mascot-tap:focus-visible{outline:2px solid var(--gold-hi);outline-offset:3px;}
    .mascot-sonar{position:absolute;inset:10px;border-radius:50%;border:2px solid var(--gold-hi);opacity:0;pointer-events:none;}
    .mascot-widget.is-bouncing .mascot-sonar{animation:apexSonar .62s cubic-bezier(.16,1,.3,1);}
    .mascot-sparks{position:absolute;inset:0;pointer-events:none;}
    .mascot-spark{position:absolute;left:50%;top:42%;width:5px;height:5px;border-radius:50%;background:var(--gold-hi);box-shadow:0 0 8px var(--gold-hi);opacity:0;}
    .mascot-widget.is-bouncing .mascot-spark{animation:apexSpark .58s ease-out forwards;}
    .apex-svg{width:108px;height:116px;overflow:visible;filter:drop-shadow(0 10px 14px rgba(0,0,0,.55));}
    .apex-body-grp{animation:apexHover 3.1s ease-in-out infinite;transform-origin:60px 65px;}
    .mascot-widget.is-bouncing .apex-body-grp{animation:apexBounce .55s cubic-bezier(.22,1,.36,1);}
    .apex-thruster{animation:apexThruster 1.5s ease-in-out infinite;transform-origin:60px 110px;fill:var(--mc-accent);transition:fill .35s ease;}
    .apex-orbit{stroke:var(--mc-accent);stroke-dasharray:8 8;animation:apexOrbit 5.5s linear infinite;opacity:.48;transition:stroke .35s ease;}
    .apex-scanline{animation:apexScan 3.2s linear infinite;fill:var(--mc-accent);opacity:.3;}
    .apex-led{fill:var(--mc-accent);stroke:var(--mc-accent);transition:fill .3s ease,stroke .3s ease;}
    .apex-beacon{fill:#fbbf24;animation:apexBeacon 1.6s ease-in-out infinite;}
    .mascot-widget.hw-live .apex-beacon{fill:#4ade80;}
    .mascot-widget.mood-alert .apex-beacon{fill:#ef4444;animation-duration:.6s;}
    .apex-eyes{transition:transform .14s ease-out;transform-origin:60px 44px;}
    .mascot-widget.is-blinking .apex-eyes{transform:scaleY(.12);}
    .apex-arm-l{transform-origin:25px 80px;transition:transform .3s ease;}
    .mascot-widget.is-bouncing .apex-arm-l{transform:rotate(-24deg);}
    .mascot-tap-label{position:absolute;bottom:-1px;font-family:var(--font-mono);font-size:8px;letter-spacing:.9px;text-transform:uppercase;font-weight:700;color:var(--gold-hi);opacity:.85;white-space:nowrap;}
    .mascot-copy{min-width:0;flex:1;display:flex;flex-direction:column;gap:2px;}
    .mascot-kicker{display:flex;align-items:center;justify-content:space-between;gap:6px;font-family:var(--font-mono);font-size:9px;letter-spacing:1.1px;text-transform:uppercase;font-weight:700;color:var(--gold);}
    .mascot-kicker-name{display:inline-flex;align-items:center;gap:5px;}
    .mascot-kicker-dot{width:6px;height:6px;border-radius:50%;background:var(--mc-accent);box-shadow:0 0 8px var(--mc-accent);}
    .mascot-mood-tag{padding:1px 6px;border-radius:999px;font-size:8px;border:1px solid var(--mc-accent);color:var(--mc-accent);background:var(--mc-soft);}
    .mascot-copy strong{display:block;margin-top:3px;font-family:var(--font-display);font-size:21px;line-height:1.05;letter-spacing:.4px;color:#fff;}
    .mascot-copy p{margin:4px 0 0;color:#cbd5e1;font-size:12.5px;line-height:1.38;min-height:34px;}
    .mascot-ctrl{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:7px;}
    .mascot-dots{display:flex;align-items:center;gap:5px;}
    .mascot-dot{width:14px;height:4px;padding:0;border:0;border-radius:99px;background:rgba(255,255,255,.16);cursor:pointer;transition:background .2s ease,width .2s ease;}
    .mascot-dot.is-active{width:22px;background:var(--mc-accent);box-shadow:0 0 8px var(--mc-accent);}
    .mascot-arrows{display:flex;gap:4px;}
    .mascot-arrow{width:24px;height:22px;border-radius:6px;border:1px solid rgba(255,255,255,.16);background:rgba(255,255,255,.06);color:#e2e8f0;font-size:12px;line-height:1;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:border-color .18s ease,color .18s ease,background .18s ease;}
    .mascot-arrow:hover{border-color:var(--gold);color:var(--gold-hi);background:rgba(245,184,0,.12);}
    /* Recent 30-minute model outlook chart */
    @keyframes dotPulse{0%{r:4.5;opacity:.7;}100%{r:13;opacity:0;}}
    .forecast-history-intro{margin:0 0 12px;color:var(--muted);font-size:13px;}
    .forecast-legend{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:0 0 10px;color:#cbd5e1;font-size:11.5px;font-weight:700;}
    .forecast-legend span{display:inline-flex;align-items:center;gap:7px;}
    .forecast-legend span[hidden]{display:none;}
    .legend-swatch{width:18px;height:3px;border-radius:4px;display:inline-block;}
    .legend-current{background:#4ade80;box-shadow:0 0 8px rgba(74,222,128,.55);}
    .legend-predicted{background:#f5b800;box-shadow:0 0 8px rgba(245,184,0,.55);}
    .legend-verified{width:8px;height:8px;border-radius:1px;border:2px solid #38bdf8;background:#0c1017;transform:rotate(45deg);}
    .legend-thresh{width:18px;height:0;border-top:2px dashed rgba(239,68,68,.75);}
    .forecast-chart-wrap{position:relative;padding:14px 12px 10px;border:1px solid rgba(255,255,255,.09);border-radius:14px;background:radial-gradient(ellipse 80% 55% at 50% 0%,rgba(245,184,0,.06),transparent 70%),#0a0e15;min-height:244px;}
    .forecast-chart-canvas{display:block;width:100%;height:264px;min-height:220px;max-height:300px;visibility:visible;}
    .forecast-chart-canvas[hidden]{display:none !important;}
    .chart-grid{stroke:rgba(255,255,255,.08);stroke-width:1;stroke-dasharray:3 5;}
    .chart-thresh{stroke:rgba(239,68,68,.62);stroke-width:1.4;stroke-dasharray:6 5;}
    .chart-thresh-lbl{fill:#fca5a5;font:700 9.5px var(--font-mono);}
    .chart-axis-label{fill:#8d9bb0;font:600 10.5px var(--font-mono);}
    .chart-time-label{fill:#95a2b8;font:600 10px var(--font-mono);}
    .chart-crosshair{stroke:rgba(245,184,0,.55);stroke-width:1.2;stroke-dasharray:4 4;pointer-events:none;opacity:0;transition:opacity .12s ease;}
    .chart-current-line{fill:none;stroke:#4ade80;stroke-width:2.8;stroke-linecap:round;stroke-linejoin:round;filter:url(#fcGlowGreen);}
    .chart-predicted-line{fill:none;stroke:#f5b800;stroke-width:2.8;stroke-linecap:round;stroke-linejoin:round;filter:url(#fcGlowGold);}
    .chart-current-dot{fill:#4ade80;stroke:#0a0e15;stroke-width:2;transition:r .14s ease;}
    .chart-predicted-dot{fill:#f5b800;stroke:#0a0e15;stroke-width:2;transition:r .14s ease;}
    .chart-verified-dot{fill:#0a0e15;stroke:#38bdf8;stroke-width:2.2;}
    .chart-pulse-ring{fill:none;stroke:#f5b800;stroke-width:1.8;animation:dotPulse 2s ease-out infinite;pointer-events:none;}
    .chart-hit{fill:transparent;cursor:crosshair;}
    .forecast-tooltip{
      position:absolute;top:12px;left:12px;z-index:8;pointer-events:none;min-width:190px;max-width:240px;
      padding:9px 11px;border-radius:10px;border:1px solid rgba(245,184,0,.45);
      background:rgba(10,14,22,.96);backdrop-filter:blur(8px);box-shadow:0 12px 28px rgba(0,0,0,.58);
      font-family:var(--font-mono);font-size:10.5px;line-height:1.45;color:#dbe4f2;
    }
    .forecast-tooltip[hidden]{display:none;}
    .ft-time{color:var(--gold-hi);font-weight:700;border-bottom:1px solid rgba(255,255,255,.09);padding-bottom:4px;margin-bottom:5px;}
    .ft-row{display:flex;justify-content:space-between;gap:10px;}
    .ft-row b{color:#fff;}
    .ft-c-green{color:#4ade80;font-weight:700;}
    .ft-c-gold{color:#ffd23f;font-weight:700;}
    .ft-c-cyan{color:#38bdf8;font-weight:700;}
    .ft-risk{display:inline-block;margin-top:5px;padding:1px 7px;border-radius:999px;font-size:9.5px;font-weight:700;border:1px solid rgba(255,255,255,.16);background:rgba(255,255,255,.06);}
    .forecast-empty{min-height:205px;display:flex;align-items:center;justify-content:center;text-align:center;padding:24px;color:var(--muted);font-size:13px;}
    .forecast-empty[hidden]{display:none;}
    .forecast-foot{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-top:11px;color:#8f9db3;font-size:11.5px;font-family:var(--font-mono);}
    .forecast-latest{color:var(--gold-hi);font-weight:700;}
    .forecast-stats{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
    .forecast-chip{padding:4px 10px;border-radius:999px;font-family:var(--font-mono);font-size:10.5px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.09);color:#cbd5e1;}
    .forecast-chip b{color:#fff;}
    @media(max-width:860px){
      .ai-layout{grid-template-columns:1fr;}
      .gauge-box{max-width:300px;margin:0 auto;width:100%;}
    }
    @media(max-width:640px){
      .hero{padding:20px 16px 18px;}
      .strip{grid-template-columns:1fr;gap:8px;}
      .strip-item{border-right:0;border-bottom:1px solid rgba(255,255,255,0.08);padding:4px 4px 8px;}
      .strip-item:last-child{border-bottom:0;padding-bottom:2px;}
      .bays{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;}
      .bay{min-height:162px;}
      .metrics{grid-template-columns:1fr;}
      .hero-grid{flex-direction:column;align-items:stretch;gap:16px;}
      .mascot-widget{width:100%;max-width:none;}
      .mascot-tap{flex:0 0 98px;width:98px;height:108px;}
      .apex-svg{width:94px;height:102px;}
      .forecast-chart-wrap{padding:8px 6px 4px;min-height:190px;}
      .forecast-chart-canvas{height:220px;min-height:190px;}
      .forecast-legend{gap:10px;}
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="/">
        <span class="logo-mark" aria-hidden="true">P</span>
        <span class="brand-text">
          <h1>Smart Parking</h1>
          <div class="brand-sub">Executive Valet Console</div>
        </span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a class="active" href="/">Overview</a>
        <a href="/my-parking">My Parking</a>
        <a class="nav-admin" href="/admin/login">Admin Login</a>
      </nav>
    </div>
  </header>
  <main class="wrap">
    <section class="hero anim-in delay-1">
      <div class="hero-grid">
        <div class="hero-copy">
          <div class="eyebrow"><span class="pill-dot" style="background:var(--gold);"></span>Real-Time Facility Telemetry</div>
          <h2>Park Smarter.<br><span>Drive Straight In.</span></h2>
          <p>Live bay occupancy and 30-minute advisory AI forecast for drivers. No barrier guesswork, zero waiting.</p>
        </div>
                <div class="mascot-widget mood-chill" id="mascot-widget" aria-label="Interactive parking assistant APEX-4">
          <button class="mascot-tap" id="mascot-tap" type="button" aria-label="Tap APEX-4 for the next live parking update">
            <span class="mascot-sonar" aria-hidden="true"></span>
            <span class="mascot-sparks" aria-hidden="true">
              <i class="mascot-spark" style="--sx:-32px;--sy:-30px;"></i>
              <i class="mascot-spark" style="--sx:30px;--sy:-34px;"></i>
              <i class="mascot-spark" style="--sx:-40px;--sy:4px;"></i>
              <i class="mascot-spark" style="--sx:42px;--sy:2px;"></i>
              <i class="mascot-spark" style="--sx:-20px;--sy:32px;"></i>
              <i class="mascot-spark" style="--sx:24px;--sy:28px;"></i>
            </span>
            <svg class="apex-svg" viewBox="0 0 120 130" role="img" aria-hidden="true">
              <defs>
                <linearGradient id="apexShell" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#2f3c52"/>
                  <stop offset="52%" stop-color="#151c28"/>
                  <stop offset="100%" stop-color="#0b0f17"/>
                </linearGradient>
                <linearGradient id="apexGold" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#ffe066"/>
                  <stop offset="55%" stop-color="#f5b800"/>
                  <stop offset="100%" stop-color="#b88200"/>
                </linearGradient>
                <linearGradient id="apexVisor" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#0f172a"/>
                  <stop offset="100%" stop-color="#03050a"/>
                </linearGradient>
                <clipPath id="apexVisorClip">
                  <rect x="31" y="30" width="58" height="32" rx="12"/>
                </clipPath>
              </defs>
              <ellipse cx="60" cy="121" rx="28" ry="5.5" fill="#000" opacity=".46"/>
              <g class="apex-body-grp">
                <ellipse class="apex-orbit" cx="60" cy="68" rx="53" ry="16" fill="none" stroke-width="1.5" transform="rotate(-11 60 68)"/>
                <ellipse class="apex-thruster" cx="60" cy="109" rx="18" ry="4" opacity=".8"/>
                <ellipse cx="60" cy="108" rx="10" ry="2.2" fill="#fff" opacity=".65"/>
                <g class="apex-arm-l">
                  <rect x="18" y="77" width="12" height="24" rx="6" fill="url(#apexShell)" stroke="url(#apexGold)" stroke-width="1.4"/>
                  <circle class="apex-led" cx="24" cy="89" r="2.3"/>
                </g>
                <g>
                  <rect x="90" y="77" width="12" height="24" rx="6" fill="url(#apexShell)" stroke="url(#apexGold)" stroke-width="1.4"/>
                  <circle class="apex-led" cx="96" cy="89" r="2.3"/>
                </g>
                <rect x="49" y="69" width="22" height="8" rx="3" fill="#0e141f" stroke="#475569" stroke-width="1"/>
                <rect x="35" y="75" width="50" height="30" rx="12" fill="url(#apexShell)" stroke="url(#apexGold)" stroke-width="1.8"/>
                <path d="M43 79 L77 79" stroke="#ffe066" stroke-width="1.2" opacity=".45" stroke-linecap="round"/>
                <circle cx="60" cy="90" r="9.5" fill="#0a0e16" stroke="url(#apexGold)" stroke-width="1.6"/>
                <text x="60" y="94.2" text-anchor="middle" fill="#ffd23f" font-family="Barlow Condensed,Arial,sans-serif" font-size="12" font-weight="800">P</text>
                <path d="M24 44 L14 35 L14 21" fill="none" stroke="url(#apexGold)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                <circle class="apex-beacon" cx="14" cy="19" r="4"/>
                <path d="M96 44 L106 35 L106 21" fill="none" stroke="url(#apexGold)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                <circle class="apex-beacon" cx="106" cy="19" r="4"/>
                <rect x="19" y="38" width="7" height="15" rx="3.5" fill="url(#apexGold)"/>
                <rect x="94" y="38" width="7" height="15" rx="3.5" fill="url(#apexGold)"/>
                <path d="M51 20 L60 9 L69 20 Z" fill="url(#apexGold)" stroke="#0b0f17" stroke-width="1"/>
                <circle class="apex-beacon" cx="60" cy="16" r="2.2"/>
                <rect x="24" y="20" width="72" height="52" rx="22" fill="url(#apexShell)" stroke="url(#apexGold)" stroke-width="2"/>
                <rect x="31" y="30" width="58" height="32" rx="12" fill="url(#apexVisor)" stroke="rgba(255,255,255,.16)" stroke-width="1.2"/>
                <g clip-path="url(#apexVisorClip)">
                  <rect class="apex-scanline" x="30" y="30" width="60" height="3"/>
                  <path d="M35 28 L52 28 L42 66 L26 66 Z" fill="#fff" opacity=".06"/>
                  <g class="apex-eyes" id="mascot-eyes">
                    <g id="mascot-face"></g>
                  </g>
                </g>
              </g>
            </svg>
            <span class="mascot-tap-label">Tap APEX-4</span>
          </button>
          <div class="mascot-copy">
            <div class="mascot-kicker">
              <span class="mascot-kicker-name"><i class="mascot-kicker-dot" aria-hidden="true"></i>APEX-4 VALET BOT</span>
              <span class="mascot-mood-tag" id="mascot-mood-tag">LIVE</span>
            </div>
            <strong id="mascot-title">Hey, driver!</strong>
            <p id="mascot-message" aria-live="polite">Syncing live bays and 30-minute AI outlook.</p>
            <div class="mascot-ctrl">
              <div class="mascot-dots" id="mascot-dots" aria-label="Mascot update slides"></div>
              <div class="mascot-arrows">
                <button class="mascot-arrow" id="mascot-prev" type="button" aria-label="Previous update">&lsaquo;</button>
                <button class="mascot-arrow" id="mascot-next" type="button" aria-label="Next update">&rsaquo;</button>
              </div>
            </div>
          </div>
        </div>
        </div>
      </div>
      <div class="strip">
        <div class="strip-item">
          <div class="strip-label">Available Bays</div>
          <strong class="strip-val" id="free">&mdash;</strong>
        </div>
        <div class="strip-item">
          <div class="strip-label">Occupied Bays</div>
          <strong class="strip-val" id="occupied">&mdash;</strong>
        </div>
        <div class="strip-item">
          <div class="strip-label">System Status</div>
          <strong class="strip-val sm" id="hardware">&mdash;</strong>
        </div>
      </div>
      <div class="hazard-line" aria-hidden="true"></div>
    </section>

    <section class="card anim-in delay-2">
      <div class="card-head">
        <h3>Live Parking Deck</h3>
        <span id="live-pill" class="pill pill-live"><span class="pill-dot"></span>Connecting...</span>
      </div>
      <div id="bays" class="bays"><div class="bay bay-loading">Connecting to live bay sensors...</div></div>
    </section>

    <section class="card anim-in delay-3">
      <div class="card-head">
        <h3>30-Minute AI Forecast</h3>
        <span id="risk-pill" class="pill pill-gold">Advisory AI</span>
      </div>
      <div class="ai-layout">
        <div class="gauge-box">
          <svg class="gauge-svg" viewBox="0 0 200 120" aria-label="Predicted occupancy gauge">
            <path class="gauge-track" d="M 20 100 A 80 80 0 0 1 180 100"></path>
            <path id="gauge-arc" class="gauge-arc" d="M 20 100 A 80 80 0 0 1 180 100"></path>
          </svg>
          <div class="gauge-readout">
            <div id="gauge-pct" class="gauge-pct">&mdash;</div>
            <div class="gauge-cap">Predicted Load</div>
          </div>
        </div>
        <div>
          <div class="metrics">
            <div class="metric"><span class="metric-label">Predicted Occupancy</span><strong id="forecast">&mdash;</strong></div>
            <div class="metric"><span class="metric-label">Prob. &ge;80% Full</span><strong id="prob">&mdash;</strong></div>
            <div class="metric"><span class="metric-label">Risk Level</span><strong id="risk">&mdash;</strong></div>
          </div>
          <p class="muted" id="ai-note">Forecast refreshes automatically. It is advisory only and does not control the barriers.</p>
        </div>
      </div>
    </section>

        <section class="card forecast-history-card anim-in delay-4">
      <div class="card-head">
        <h3>AI Forecast Trend</h3>
        <span class="pill pill-gold">30-minute outlooks</span>
      </div>
      <p class="forecast-history-intro">Hover or tap any snapshot to compare current occupied bays against the Stage 2 Random Forest 30-minute forecast.</p>
      <div class="forecast-legend" aria-label="Chart legend">
        <span><i class="legend-swatch legend-current"></i>Occupied at snapshot</span>
        <span><i class="legend-swatch legend-predicted"></i>Predicted +30 min</span>
        <span id="legend-verified" hidden><i class="legend-verified"></i>Verified +30 min actual</span>
        <span><i class="legend-thresh"></i>80% full threshold</span>
      </div>
      <div class="forecast-chart-wrap" id="forecast-chart-wrap">
        <canvas id="forecast-history-chart" class="forecast-chart-canvas" width="760" height="264" role="img" aria-label="Recent actual and predicted parking occupancy trend" hidden></canvas>
        <div id="forecast-tooltip" class="forecast-tooltip" role="status" hidden></div>
        <div id="forecast-history-empty" class="forecast-empty">Loading recent AI forecast history...</div>
      </div>
      <div class="forecast-stats" id="forecast-stats" hidden></div>
      <div class="forecast-foot">
        <span id="forecast-history-summary">Waiting for forecast history...</span>
        <span class="forecast-latest" id="forecast-history-latest">30-minute prediction</span>
      </div>
    </section>
  </main>

  <script>
    // Driver page has its own JavaScript scope. Keep its HTML escaping helper
    // local here; the admin dashboard's esc() function is not accessible.
    function esc(value) {
      return String(value == null ? "" : value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replaceAll(String.fromCharCode(34), "&quot;")
        .replaceAll(String.fromCharCode(39), "&#39;");
    }

    let inflight = false;
    let lastBayKey = "";
    const CAR_SVG = {{ lambo_svg|tojson }};
    const DRIVER_INITIAL_BAYS = {{ initial_bays|tojson }} || [0,0,0,0];
    const DRIVER_INITIAL_VEHICLES = {{ initial_vehicle_by_bay|tojson }} || {};
    let lastBayStates = DRIVER_INITIAL_BAYS.map(Boolean);
    let bayCardsInitialized = false;

    const bayAnimControllers = new Map();

    function cancelBayAnimation(bayKey) {
      const active = bayAnimControllers.get(String(bayKey));
      if (!active) return;
      bayAnimControllers.delete(String(bayKey));
      active.anim.onfinish = null;
      active.anim.oncancel = null;
      active.anim.cancel();
      active.overlay.remove();
    }

    function animateDriverBayArrival(card) {
      const slot = card && card.querySelector(".bay-slot");
      if (!slot) return;
      const bayKey = String(card.dataset.bay || "");
      card.dataset.occState = "1";
      cancelBayAnimation(bayKey);
      const overlay = document.createElement("div");
      overlay.className = "bay-motion-car";
      overlay.innerHTML = CAR_SVG;
      slot.appendChild(overlay);
      const animation = overlay.animate([
        { transform: "translate3d(-150px,0,0) rotate(90deg) scale(.88)", opacity: 1, offset: 0 },
        { transform: "translate3d(-48px,0,0) rotate(90deg) scale(.96)", opacity: 1, offset: .62 },
        { transform: "translate3d(-15px,-2px,0) rotate(42deg) scale(.99)", opacity: 1, offset: .84 },
        { transform: "translate3d(0,0,0) rotate(0deg) scale(1)", opacity: 1, offset: 1 }
      ], { duration: 1250, easing: "linear", fill: "forwards" });
      bayAnimControllers.set(bayKey, { anim: animation, overlay: overlay });
      animation.onfinish = () => {
        const active = bayAnimControllers.get(bayKey);
        if (!active || active.anim !== animation || card.dataset.occState !== "1") return;
        bayAnimControllers.delete(bayKey);
        overlay.remove();
        card.classList.remove("is-arriving");
      };
      animation.oncancel = () => {
        const active = bayAnimControllers.get(bayKey);
        if (active && active.anim === animation) bayAnimControllers.delete(bayKey);
        overlay.remove();
      };
    }

    function animateDriverBayDeparture(card) {
      const slot = card && card.querySelector(".bay-slot");
      if (!slot) return;
      const bayKey = String(card.dataset.bay || "");
      card.dataset.occState = "0";
      cancelBayAnimation(bayKey);
      const overlay = document.createElement("div");
      overlay.className = "bay-motion-car";
      overlay.innerHTML = CAR_SVG;
      slot.appendChild(overlay);
      const animation = overlay.animate([
        { transform: "translate3d(0,0,0) rotate(0deg) scale(1)", opacity: 1, offset: 0 },
        { transform: "translate3d(0,0,0) rotate(180deg) scale(.98)", opacity: 1, offset: .30 },
        { transform: "translate3d(0,64px,0) rotate(180deg) scale(.9)", opacity: .95, offset: .76 },
        { transform: "translate3d(0,100px,0) rotate(180deg) scale(.82)", opacity: 0, offset: 1 }
      ], { duration: 1050, easing: "linear", fill: "forwards" });
      bayAnimControllers.set(bayKey, { anim: animation, overlay: overlay });
      animation.onfinish = () => {
        const active = bayAnimControllers.get(bayKey);
        if (!active || active.anim !== animation || card.dataset.occState !== "0") return;
        bayAnimControllers.delete(bayKey);
        overlay.remove();
        slot.innerHTML = '<div class="open-p">P</div>';
        card.className = "bay free";
        const label = card.querySelector(".bay-state");
        const idLabel = card.querySelector(".bay-id");
        if (label) label.textContent = "AVAILABLE";
        if (idLabel) idLabel.textContent = "";
      };
      animation.oncancel = () => {
        const active = bayAnimControllers.get(bayKey);
        if (active && active.anim === animation) bayAnimControllers.delete(bayKey);
        overlay.remove();
      };
    }

    function setTextFlash(id, val) {
      const el = document.getElementById(id);
      if (!el) return;
      if (el.textContent !== val) {
        el.textContent = val;
        el.classList.remove("val-flash");
        void el.offsetWidth;
        el.classList.add("val-flash");
      }
    }

    function riskKind(r) {
      const u = String(r || "").toUpperCase();
      if (u.includes("HIGH") || u.includes("FULL")) return "high";
      if (u.includes("MED") || u.includes("MOD")) return "med";
      if (u.includes("LOW")) return "low";
      return "";
    }

    function updateGauge(pct, rk) {
      const arc = document.getElementById("gauge-arc");
      const label = document.getElementById("gauge-pct");
      const total = 251.33;
      if (pct == null || !Number.isFinite(Number(pct))) {
        arc.style.strokeDashoffset = String(total);
        label.textContent = "-";
        return;
      }
      const clamped = Math.max(0, Math.min(100, Number(pct)));
      arc.style.strokeDashoffset = String(total * (1 - clamped / 100));
      let color = "#22c55e";
      if (rk === "high" || clamped >= 80) color = "#ef4444";
      else if (rk === "med" || clamped >= 50) color = "#f5b800";
      arc.style.stroke = color;
      arc.style.filter = "drop-shadow(0 0 8px " + color + "66)";
      label.textContent = clamped.toFixed(1) + "%";
    }

    const SVG_NS = "http://www.w3.org/2000/svg";
    function addSvgEl(parent, tag, attrs, textValue) {
      const el = document.createElementNS(SVG_NS, tag);
      Object.entries(attrs || {}).forEach(([key, value]) => el.setAttribute(key, String(value)));
      if (textValue != null) el.textContent = String(textValue);
      parent.appendChild(el);
      return el;
    }

    let mascotMessages = [];
    let mascotMessageIndex = 0;
    let mascotHasInteracted = false;
    let mascotBounceTimer = null;

    function renderMascotFace(mood) {
      const face = document.getElementById("mascot-face");
      if (!face) return;
      face.innerHTML = "";
      if (mood === "alert") {
        addSvgEl(face, "path", { d: "M41 39 L51 45 M51 39 L41 45", stroke: "#f87171", "stroke-width": 3, "stroke-linecap": "round" });
        addSvgEl(face, "path", { d: "M69 39 L79 45 M79 39 L69 45", stroke: "#f87171", "stroke-width": 3, "stroke-linecap": "round" });
        addSvgEl(face, "path", { d: "M49 55 L54 51 L60 55 L66 51 L71 55", fill: "none", stroke: "#fca5a5", "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round" });
      } else if (mood === "warn") {
        addSvgEl(face, "path", { d: "M40 37 L53 41", stroke: "#fbbf24", "stroke-width": 2.4, "stroke-linecap": "round" });
        addSvgEl(face, "path", { d: "M80 37 L67 41", stroke: "#fbbf24", "stroke-width": 2.4, "stroke-linecap": "round" });
        addSvgEl(face, "ellipse", { cx: 47, cy: 45, rx: 4.5, ry: 4.5, fill: "#fbbf24" });
        addSvgEl(face, "ellipse", { cx: 73, cy: 45, rx: 4.5, ry: 4.5, fill: "#fbbf24" });
        addSvgEl(face, "path", { d: "M50 55 Q55 52 60 55 T70 55", fill: "none", stroke: "#fde68a", "stroke-width": 2.3, "stroke-linecap": "round" });
      } else if (mood === "scan") {
        addSvgEl(face, "rect", { x: 40, y: 39, width: 14, height: 8, rx: 4, fill: "#ffd23f" });
        addSvgEl(face, "rect", { x: 66, y: 39, width: 14, height: 8, rx: 4, fill: "#ffd23f" });
        addSvgEl(face, "circle", { cx: 47, cy: 43, r: 2, fill: "#0a0e16" });
        addSvgEl(face, "circle", { cx: 73, cy: 43, r: 2, fill: "#0a0e16" });
        addSvgEl(face, "path", { d: "M49 54 L53 54 M57 52 L57 56 M63 51 L63 57 M67 54 L71 54", stroke: "#ffe066", "stroke-width": 2.2, "stroke-linecap": "round" });
      } else if (mood === "tech") {
        addSvgEl(face, "circle", { cx: 47, cy: 43, r: 6, fill: "none", stroke: "#38bdf8", "stroke-width": 2.2 });
        addSvgEl(face, "circle", { cx: 73, cy: 43, r: 6, fill: "none", stroke: "#38bdf8", "stroke-width": 2.2 });
        addSvgEl(face, "circle", { cx: 47, cy: 43, r: 2.3, fill: "#7dd3fc" });
        addSvgEl(face, "circle", { cx: 73, cy: 43, r: 2.3, fill: "#7dd3fc" });
        addSvgEl(face, "line", { x1: 52, y1: 54, x2: 68, y2: 54, stroke: "#38bdf8", "stroke-width": 2.2, "stroke-linecap": "round", "stroke-dasharray": "3 3" });
      } else {
        addSvgEl(face, "rect", { x: 41, y: 38, width: 12, height: 10, rx: 5, fill: "#4ade80" });
        addSvgEl(face, "rect", { x: 67, y: 38, width: 12, height: 10, rx: 5, fill: "#4ade80" });
        addSvgEl(face, "circle", { cx: 45, cy: 41, r: 1.8, fill: "#ecfdf5" });
        addSvgEl(face, "circle", { cx: 71, cy: 41, r: 1.8, fill: "#ecfdf5" });
        addSvgEl(face, "path", { d: "M49 53 Q60 60 71 53", fill: "none", stroke: "#4ade80", "stroke-width": 2.6, "stroke-linecap": "round" });
      }
    }

    function buildMascotMessages(d) {
      const bays = Array.isArray(d.bays) ? d.bays : [];
      const free = Number(d.free_slots ?? 0);
      const occupied = Number(d.occupied ?? 0);
      const openNames = bays.map((b, i) => (b ? null : "0" + (i + 1))).filter(Boolean);
      const predicted = d.pred_bays == null ? null : Number(d.pred_bays);
      const prob = d.fullness_prob == null ? null : Number(d.fullness_prob);
      const risk = String(d.ai_risk || "Advisory AI");
      const riskUpper = risk.toUpperCase();
      const isAlert = riskUpper.includes("HIGH") || riskUpper.includes("FULL");
      const isWarn = riskUpper.includes("MED") || riskUpper.includes("MOD");
      const riskMood = isAlert ? "alert" : (isWarn ? "warn" : "chill");
      const delta = predicted == null ? null : predicted - occupied;
      const trendWord = delta == null ? "" : (delta > 0.25 ? " Trending busier." : (delta < -0.25 ? " Easing down soon." : " Holding steady."));
      const tipMsg = free === 0
        ? "Lot is packed right now. Check back shortly for a departing car."
        : (isAlert || (prob != null && prob >= 70)
          ? "Fill-up risk is elevated. Drive in now to lock down a bay."
          : "Plenty of breathing room. Cruise straight in without rushing.");
      const widget = document.getElementById("mascot-widget");
      if (widget) widget.classList.toggle("hw-live", Boolean(d.hardware_synced));

      mascotMessages = [
        {
          mood: free === 0 ? "alert" : "chill",
          tag: free === 0 ? "FULL" : (free + " OPEN"),
          title: free === 0 ? "Lot Full Right Now" : (openNames.length === 1 ? "Last Bay Open!" : "Cleared for Entry!"),
          message: free === 0
            ? "All 4 bays are occupied right now. Standby for the next departure."
            : (openNames.length ? "Bay" + (openNames.length > 1 ? "s " : " ") + openNames.join(", ") + " ready to park." : free + " of 4 bays available right now.")
        },
        {
          mood: "scan",
          tag: "+30 MIN",
          title: predicted == null ? "AI Warming Up" : (predicted.toFixed(2) + " / 4 Forecast"),
          message: predicted == null
            ? "No 30-minute forecast snapshot is ready yet."
            : "Expected load is " + (Number(d.pred_occ_pct || 0).toFixed(1)) + "% in 30 minutes." + trendWord
        },
        {
          mood: riskMood,
          tag: isAlert ? "HIGH" : (isWarn ? "WATCH" : "CLEAR"),
          title: "Risk: " + risk,
          message: "Now at " + occupied + "/4 occupied" + (prob == null ? "." : " with " + prob.toFixed(1) + "% chance of reaching >=80% full.")
        },
        {
          mood: free === 0 ? "alert" : (isAlert ? "warn" : "chill"),
          tag: "TIP",
          title: "Valet Game Plan",
          message: tipMsg
        },
        {
          mood: "tech",
          tag: d.hardware_synced ? "LIVE" : "SIM",
          title: d.hardware_synced ? "Sensors Locked In" : "Simulation Mode",
          message: d.hardware_synced
            ? "Receiving live hardware gate and IR bay telemetry."
            : "Running in software simulation or waiting for ESP32 packets."
        }
      ];

      renderMascotDots();
      if (!mascotHasInteracted) {
        mascotMessageIndex = 0;
        showMascotMessage(0);
      } else {
        mascotMessageIndex = mascotMessageIndex % mascotMessages.length;
        showMascotMessage(mascotMessageIndex);
      }
    }

    function renderMascotDots() {
      const host = document.getElementById("mascot-dots");
      if (!host || host.children.length === mascotMessages.length) return;
      host.innerHTML = "";
      mascotMessages.forEach((item, idx) => {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = "mascot-dot";
        dot.setAttribute("aria-label", "Show slide " + (idx + 1) + ": " + item.tag);
        dot.addEventListener("click", () => {
          mascotHasInteracted = true;
          mascotMessageIndex = idx;
          showMascotMessage(idx);
          triggerMascotBounce();
        });
        host.appendChild(dot);
      });
    }

    function showMascotMessage(index) {
      if (!mascotMessages.length) return;
      const item = mascotMessages[index];
      const widget = document.getElementById("mascot-widget");
      if (widget) {
        widget.classList.remove("mood-chill", "mood-scan", "mood-warn", "mood-alert", "mood-tech");
        widget.classList.add("mood-" + item.mood);
      }
      renderMascotFace(item.mood);
      const tag = document.getElementById("mascot-mood-tag");
      const title = document.getElementById("mascot-title");
      const msg = document.getElementById("mascot-message");
      if (tag) tag.textContent = item.tag;
      if (title) title.textContent = item.title;
      if (msg) msg.textContent = item.message;
      const dots = document.querySelectorAll("#mascot-dots .mascot-dot");
      dots.forEach((dot, i) => dot.classList.toggle("is-active", i === index));
    }

    function triggerMascotBounce() {
      const widget = document.getElementById("mascot-widget");
      if (!widget) return;
      widget.classList.remove("is-bouncing");
      void widget.offsetWidth;
      widget.classList.add("is-bouncing");
      if (mascotBounceTimer) clearTimeout(mascotBounceTimer);
      mascotBounceTimer = setTimeout(() => widget.classList.remove("is-bouncing"), 660);
    }

    function stepMascot(delta) {
      if (!mascotMessages.length) {
        const msg = document.getElementById("mascot-message");
        if (msg) msg.textContent = "Connecting to the live parking system...";
        return;
      }
      mascotHasInteracted = true;
      mascotMessageIndex = (mascotMessageIndex + delta + mascotMessages.length) % mascotMessages.length;
      showMascotMessage(mascotMessageIndex);
      triggerMascotBounce();
    }

    document.getElementById("mascot-tap").addEventListener("click", () => stepMascot(1));
    document.getElementById("mascot-prev").addEventListener("click", () => stepMascot(-1));
    document.getElementById("mascot-next").addEventListener("click", () => stepMascot(1));

    renderMascotFace("chill");

    if (!window.matchMedia || !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const heroEl = document.querySelector(".hero");
      const eyesEl = document.getElementById("mascot-eyes");
      if (heroEl && eyesEl) {
        heroEl.addEventListener("mousemove", ev => {
          const rect = document.getElementById("mascot-tap").getBoundingClientRect();
          const cx = rect.left + rect.width / 2;
          const cy = rect.top + rect.height * 0.4;
          const dx = Math.max(-1, Math.min(1, (ev.clientX - cx) / 180));
          const dy = Math.max(-1, Math.min(1, (ev.clientY - cy) / 130));
          eyesEl.style.transform = "translate(" + (dx * 3.2).toFixed(2) + "px," + (dy * 2.1).toFixed(2) + "px)";
        });
        heroEl.addEventListener("mouseleave", () => {
          eyesEl.style.transform = "";
        });
      }
      const scheduleBlink = () => {
        setTimeout(() => {
          const w = document.getElementById("mascot-widget");
          if (w && !document.hidden) {
            w.classList.add("is-blinking");
            setTimeout(() => w.classList.remove("is-blinking"), 145);
          }
          scheduleBlink();
        }, 3200 + Math.random() * 2400);
      };
      scheduleBlink();
    }

    // ---- Responsive Canvas AI Forecast Trend Chart ----
    function isValidNum(v) {
      return v !== null && v !== undefined && String(v).trim() !== "" && Number.isFinite(Number(v));
    }

    function shortClockLabel(raw) {
      const value = String(raw || "");
      return value.length >= 16 ? value.slice(11, 16) : "";
    }

    let lastForecastHistory = [];
    let forecastCanvasBound = false;

    function renderForecastHistory(rows) {
      const canvas = document.getElementById("forecast-history-chart");
      const wrap = document.getElementById("forecast-chart-wrap");
      const tip = document.getElementById("forecast-tooltip");
      const empty = document.getElementById("forecast-history-empty");
      const statsEl = document.getElementById("forecast-stats");
      const legendVerified = document.getElementById("legend-verified");
      const summary = document.getElementById("forecast-history-summary");
      const latestLabel = document.getElementById("forecast-history-latest");
      if (!canvas || !wrap || !empty || !summary || !latestLabel) return;

      const history = (Array.isArray(rows) ? rows : []).filter(row =>
        row && isValidNum(row.occupied_bays) && isValidNum(row.pred_bays)
      ).slice(-12);
      lastForecastHistory = history;
      if (tip) tip.hidden = true;

      const ctx = canvas.getContext ? canvas.getContext("2d") : null;
      if (!ctx) {
        canvas.hidden = true;
        empty.hidden = false;
        empty.textContent = "This browser could not create the forecast chart. Try refreshing the page or using a recent browser.";
        summary.textContent = "Chart renderer unavailable";
        latestLabel.textContent = "Forecast data is still available above";
        return;
      }

      if (!history.length) {
        canvas.hidden = true;
        empty.hidden = false;
        if (statsEl) { statsEl.hidden = true; statsEl.textContent = ""; }
        if (legendVerified) legendVerified.hidden = true;
        empty.textContent = "The chart will appear after the AI records its first forecast update.";
        summary.textContent = "No forecast history recorded yet";
        latestLabel.textContent = "Waiting for AI data";
        return;
      }

      canvas.hidden = false;
      empty.hidden = true;

      const cssWidth = Math.max(300, Math.floor(canvas.getBoundingClientRect().width || wrap.clientWidth || 760));
      const cssHeight = Math.max(190, Math.floor(canvas.getBoundingClientRect().height || 264));
      const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssWidth, cssHeight);
      ctx.fillStyle = "#0a0e15";
      ctx.fillRect(0, 0, cssWidth, cssHeight);

      const left = 48, right = 45, top = 24, bottom = 38;
      const plotW = Math.max(100, cssWidth - left - right);
      const plotH = Math.max(80, cssHeight - top - bottom);
      const baseY = top + plotH;
      const actualValues = history.map(r => Math.max(0, Math.min(4, Number(r.occupied_bays))));
      const predictedValues = history.map(r => Math.max(0, Math.min(4, Number(r.pred_bays))));
      const maxData = Math.max(0, ...actualValues, ...predictedValues);
      // Zoom small occupancy values while keeping the labels explicit. Full
      // capacity remains 4 bays; the chart never fabricates or rescales values.
      let maxY;
      if (maxData <= 0.05) maxY = 0.05;
      else if (maxData <= 0.25) maxY = Math.max(0.25, Math.ceil(maxData * 20) / 20);
      else if (maxData <= 1) maxY = Math.max(1, Math.ceil(maxData * 4) / 4);
      else maxY = 4;
      const yFor = value => baseY - (Math.max(0, Math.min(maxY, value)) / maxY) * plotH;
      const xFor = index => history.length === 1 ? left + plotW / 2 : left + (index / (history.length - 1)) * plotW;

      // Grid, tick labels, and zero baseline.
      ctx.save();
      ctx.font = "11px Segoe UI, Arial, sans-serif";
      ctx.textBaseline = "middle";
      for (let tick = 0; tick <= 4; tick += 1) {
        const value = (maxY * tick) / 4;
        const y = yFor(value);
        ctx.beginPath();
        ctx.setLineDash(tick === 0 ? [] : [3, 5]);
        ctx.strokeStyle = tick === 0 ? "rgba(255,255,255,.22)" : "rgba(255,255,255,.10)";
        ctx.lineWidth = 1;
        ctx.moveTo(left, y);
        ctx.lineTo(cssWidth - right, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#9aa8ba";
        ctx.textAlign = "right";
        ctx.fillText(value.toFixed(maxY < 1 ? 2 : 1), left - 10, y);
        ctx.textAlign = "left";
        ctx.fillText((value / 4 * 100).toFixed(0) + "%", cssWidth - right + 8, y);
      }
      ctx.fillStyle = "#aab6c7";
      ctx.textAlign = "left";
      ctx.fillText("BAYS", 8, 11);

      // 80% capacity threshold when it fits the visible scale.
      if (maxY >= 3.2) {
        const y80 = yFor(3.2);
        ctx.beginPath();
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = "rgba(248,113,113,.72)";
        ctx.moveTo(left, y80);
        ctx.lineTo(cssWidth - right, y80);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#fca5a5";
        ctx.textAlign = "right";
        ctx.fillText("80% FULL", cssWidth - right - 2, y80 - 10);
      }

      const series = [
        { values: actualValues, color: "#4ade80", fill: "rgba(74,222,128,.10)", label: "Actual occupancy" },
        { values: predictedValues, color: "#f5b800", fill: "rgba(245,184,0,.10)", label: "Predicted +30 min" }
      ];
      const positions = [];
      series.forEach(item => {
        const pts = item.values.map((value, index) => ({ x: xFor(index), y: yFor(value), value }));
        positions.push(pts);
        if (pts.length > 1) {
          ctx.beginPath();
          ctx.moveTo(pts[0].x, baseY);
          pts.forEach(pt => ctx.lineTo(pt.x, pt.y));
          ctx.lineTo(pts[pts.length - 1].x, baseY);
          ctx.closePath();
          ctx.fillStyle = item.fill;
          ctx.fill();
          ctx.beginPath();
          pts.forEach((pt, index) => index === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y));
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 3;
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.shadowColor = item.color;
          ctx.shadowBlur = 7;
          ctx.stroke();
          ctx.shadowBlur = 0;
        }
        if (pts.length === 1) {
          ctx.beginPath();
          ctx.moveTo(Math.max(left, pts[0].x - 12), pts[0].y);
          ctx.lineTo(Math.min(cssWidth - right, pts[0].x + 12), pts[0].y);
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 3;
          ctx.lineCap = "round";
          ctx.stroke();
        }
        pts.forEach((pt, index) => {
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, index === pts.length - 1 ? 5.5 : 4, 0, Math.PI * 2);
          ctx.fillStyle = item.color;
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#0a0e15";
          ctx.stroke();
        });
      });

      const tickEvery = history.length <= 6 ? 1 : (history.length <= 9 ? 2 : 3);
      history.forEach((row, index) => {
        if (index !== 0 && index !== history.length - 1 && index % tickEvery !== 0) return;
        ctx.fillStyle = "#9aa8ba";
        ctx.textAlign = "center";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(shortClockLabel(row.predicted_at) || ("#" + (index + 1)), xFor(index), cssHeight - 14);
      });
      ctx.restore();

      // Pointer/touch inspection. Store current positions; no SVG hit-target stack.
      canvas._forecastPositions = positions;
      canvas._forecastHistory = history;
      const showAtPointer = event => {
        const activeHistory = canvas._forecastHistory || [];
        if (!tip || !activeHistory.length) return;
        const rect = canvas.getBoundingClientRect();
        const pointX = event.clientX - rect.left;
        const pointLeft = 48;
        const pointWidth = Math.max(100, rect.width - pointLeft - 45);
        const index = activeHistory.length === 1
          ? 0
          : Math.max(0, Math.min(activeHistory.length - 1, Math.round(((pointX - pointLeft) / pointWidth) * (activeHistory.length - 1))));
        const row = activeHistory[index];
        if (!row) return;
        tip.textContent = "";
        const title = document.createElement("div");
        title.className = "ft-time";
        title.textContent = String(row.predicted_at || "Forecast snapshot");
        const actual = document.createElement("div");
        actual.className = "ft-row";
        actual.textContent = "Actual: " + Number(row.occupied_bays).toFixed(0) + "/4 bays";
        const predicted = document.createElement("div");
        predicted.className = "ft-row";
        predicted.textContent = "Predicted +30 min: " + Number(row.pred_bays).toFixed(2) + "/4 bays";
        tip.append(title, actual, predicted);
        const wrapRect = wrap.getBoundingClientRect();
        const tipWidth = tip.offsetWidth || 205;
        let leftPx = pointX + 14;
        if (leftPx + tipWidth > wrapRect.width - 8) leftPx = Math.max(8, pointX - tipWidth - 14);
        tip.style.left = Math.round(leftPx) + "px";
        tip.hidden = false;
      };
      if (!forecastCanvasBound) {
        canvas.addEventListener("pointermove", showAtPointer);
        canvas.addEventListener("pointerdown", showAtPointer);
        canvas.addEventListener("pointerleave", () => { if (tip) tip.hidden = true; });
        forecastCanvasBound = true;
      }

      const latest = history[history.length - 1];
      const latestOcc = Number(latest.occupied_bays);
      const latestPred = Number(latest.pred_bays);
      const peakPred = Math.max(...predictedValues);
      const verified = history.filter(row => isValidNum(row.actual_bays));
      if (statsEl) {
        statsEl.textContent = "";
        const chips = [
          ["Latest change", ((latestPred - latestOcc) >= 0 ? "+" : "") + (latestPred - latestOcc).toFixed(2) + " bays"],
          ["Peak forecast", peakPred.toFixed(2) + "/4 bays"],
          ["Scale", maxY.toFixed(maxY < 1 ? 2 : 1) + " bays"]
        ];
        if (isValidNum(latest.prob_full_pct)) chips.push(["P(>=80%)", Number(latest.prob_full_pct).toFixed(1) + "%"]);
        if (verified.length) {
          const mae = verified.reduce((sum, row) => sum + Math.abs(Number(row.pred_bays) - Number(row.actual_bays)), 0) / verified.length;
          chips.push(["Verified MAE", mae.toFixed(2) + " bays"]);
        }
        chips.forEach(([label, value]) => {
          const chip = document.createElement("span");
          chip.className = "forecast-chip";
          chip.textContent = label + ": ";
          const bold = document.createElement("b");
          bold.textContent = value;
          chip.appendChild(bold);
          statsEl.appendChild(chip);
        });
        statsEl.hidden = false;
      }
      if (legendVerified) legendVerified.hidden = !verified.length;
      summary.textContent = history.length + " recent model snapshots · latest at " + (shortClockLabel(latest.predicted_at) || "latest update");
      latestLabel.textContent = "30 min: " + latestPred.toFixed(2) + " / 4 bays";
    }

    window.addEventListener("resize", () => {
      if (lastForecastHistory.length) renderForecastHistory(lastForecastHistory);
    });

    let forecastHistoryBusy = false;
    async function refreshForecastHistory() {
      if (forecastHistoryBusy || document.hidden) return;
      forecastHistoryBusy = true;
      try {
        const response = await fetch("/api/ai-forecast-history", {
          cache: "no-store", credentials: "same-origin", headers: { "Accept": "application/json" }
        });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();
        renderForecastHistory(data.history || []);
      } catch (error) {
        const canvas = document.getElementById("forecast-history-chart");
        const tip = document.getElementById("forecast-tooltip");
        const empty = document.getElementById("forecast-history-empty");
        const statsEl = document.getElementById("forecast-stats");
        const legendVerified = document.getElementById("legend-verified");
        const summary = document.getElementById("forecast-history-summary");
        const latestLabel = document.getElementById("forecast-history-latest");
        if (canvas) canvas.hidden = true;
        if (tip) tip.hidden = true;
        if (statsEl) statsEl.hidden = true;
        if (legendVerified) legendVerified.hidden = true;
        if (empty) {
          empty.hidden = false;
          empty.textContent = "Forecast history is temporarily unavailable. The live occupancy and AI summary above will continue updating.";
        }
        if (summary) summary.textContent = "Unable to load forecast history";
        if (latestLabel) latestLabel.textContent = "Retrying...";
      } finally {
        forecastHistoryBusy = false;
      }
    }

    async function refresh() {
      if (inflight || document.hidden) return;
      inflight = true;
      const ctl = new AbortController();
      // The driver page may be opened through an HTTPS tunnel or a mobile network.
      // Allow slower, legitimate API responses; the in-flight guard prevents overlap.
      const t = setTimeout(() => ctl.abort(), 10000);
      const livePill = document.getElementById("live-pill");
      try {
        const r = await fetch("/api/status", {
          cache: "no-store",
          credentials: "same-origin",
          headers: { "Accept": "application/json" },
          signal: ctl.signal
        });
        if (!r.ok) throw new Error("HTTP " + r.status);
        const contentType = (r.headers.get("content-type") || "").toLowerCase();
        if (!contentType.includes("application/json")) {
          throw new Error("Expected JSON from /api/status; received " + (contentType || "unknown content type"));
        }
        const d = await r.json();
        const baysArr = (d.bays || []).map(Boolean);
        const baysHost = document.getElementById("bays");
        if (!bayCardsInitialized) {
          // Render the exact occupancy snapshot captured when / was requested.
          // If the administrator assigns a bay while this page is open (even
          // before the first API poll), the first poll detects the difference
          // and plays the arrival animation instead of popping the car in.
          const snapshot = lastBayStates.slice();
          baysHost.innerHTML = snapshot.map((occupied, i) => {
            const vid = String(DRIVER_INITIAL_VEHICLES[String(i + 1)] || "");
            return '<div class="bay ' + (occupied ? "occ" : "free") + '" data-bay="' + (i + 1) + '" data-occ-state="' + (occupied ? "1" : "0") + '">' +
              '<div class="bay-led"></div>' +
              '<div class="bay-num">BAY 0' + (i + 1) + '</div>' +
              '<div class="bay-slot">' + (occupied ? CAR_SVG : '<div class="open-p">P</div>') + '</div>' +
              '<div class="bay-id">' + esc(vid) + '</div>' +
              '<div class="bay-state">' + (occupied ? "OCCUPIED" : "AVAILABLE") + '</div>' +
            '</div>';
          }).join("");
          bayCardsInitialized = true;
          baysArr.forEach((occupied, i) => {
            const wasOccupied = Boolean(snapshot[i]);
            if (occupied === wasOccupied) return;
            const card = baysHost.querySelector('.bay[data-bay="' + (i + 1) + '"]');
            if (!card) return;
            card.dataset.occState = occupied ? "1" : "0";
            const liveVehicleId = String((d.vehicles_by_bay || {})[String(i + 1)] || "");
            const bayId = card.querySelector(".bay-id");
            if (bayId && liveVehicleId) bayId.textContent = liveVehicleId;
            const slot = card.querySelector(".bay-slot");
            const stateLabel = card.querySelector(".bay-state");
            if (occupied) {
              card.className = "bay occ is-arriving";
              slot.innerHTML = CAR_SVG;
              if (stateLabel) stateLabel.textContent = "OCCUPIED";
              animateDriverBayArrival(card);
            } else {
              card.className = "bay free is-departing";
              slot.innerHTML = CAR_SVG;
              if (stateLabel) stateLabel.textContent = "DEPARTING";
              animateDriverBayDeparture(card);
            }
          });
          lastBayStates = baysArr.slice();
        } else {
          baysArr.forEach((occupied, i) => {
            const card = baysHost.querySelector('.bay[data-bay="' + (i + 1) + '"]');
            if (!card) return;
            const wasOccupied = Boolean(lastBayStates[i]);
            card.dataset.occState = occupied ? "1" : "0";
            const liveVehicleId = String((d.vehicles_by_bay || {})[String(i + 1)] || "");
            const bayId = card.querySelector(".bay-id");
            if (bayId) {
              if (occupied) bayId.textContent = liveVehicleId;
              else if (!card.classList.contains("is-departing")) bayId.textContent = "";
            }
            if (occupied === wasOccupied) return;
            const slot = card.querySelector(".bay-slot");
            const stateLabel = card.querySelector(".bay-state");
            if (occupied) {
              card.className = "bay occ is-arriving";
              slot.innerHTML = CAR_SVG;
              if (stateLabel) stateLabel.textContent = "OCCUPIED";
              animateDriverBayArrival(card);
            } else {
              card.className = "bay free is-departing";
              slot.innerHTML = CAR_SVG;
              if (stateLabel) stateLabel.textContent = "DEPARTING";
              animateDriverBayDeparture(card);
            }
          });
          lastBayStates = baysArr.slice();
        }
        setTextFlash("free", d.free_slots + " / 4");
        setTextFlash("occupied", d.occupied + " / 4");
        setTextFlash("hardware", d.hardware_synced ? "Online" : "Simulation / waiting");
        setTextFlash("forecast", (d.pred_bays == null || d.pred_occ_pct == null)
          ? "Not available"
          : Number(d.pred_bays).toFixed(2) + " / 4 (" + Number(d.pred_occ_pct).toFixed(1) + "%)");
        setTextFlash("prob", d.fullness_prob == null ? "-" : Number(d.fullness_prob).toFixed(1) + "%");
        const rk = riskKind(d.ai_risk);
        const riskEl = document.getElementById("risk");
        riskEl.textContent = d.ai_risk || "-";
        riskEl.className = rk ? ("risk-" + rk) : "";
        const riskPill = document.getElementById("risk-pill");
        riskPill.textContent = "";
        const rDot = document.createElement("span");
        rDot.className = "pill-dot";
        riskPill.appendChild(rDot);
        riskPill.appendChild(document.createTextNode(d.ai_risk || "Advisory AI"));
        riskPill.className = rk ? ("pill pill-" + rk) : "pill pill-gold";
        updateGauge(d.pred_occ_pct, rk);
        buildMascotMessages(d);
        document.getElementById("ai-note").textContent = d.ai_note || "Forecast refreshes automatically. It does not control the barriers.";
        livePill.innerHTML = '<span class="pill-dot"></span>Live';
        livePill.className = "pill pill-live";
      } catch (e) {
        const hardwareEl = document.getElementById("hardware");
        const reason = (e && e.name === "AbortError")
          ? "API timeout (10s)"
          : ((e && e.message) ? e.message : "Network/CORS error");
        hardwareEl.textContent = reason;
        livePill.innerHTML = '<span class="pill-dot"></span>Reconnecting...';
        livePill.className = "pill pill-err";
        console.warn("Driver status refresh failed:", e);
      } finally {
        clearTimeout(t);
        inflight = false;
      }
    }
    refresh();
    refreshForecastHistory();
    setInterval(refresh, 3000);
    setInterval(refreshForecastHistory, 15000);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) { refresh(); refreshForecastHistory(); } });
  </script>
</body>
</html>
"""

SCAN_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="theme-patch" content="stage5-obsidian-gold">
  <title>Gate Camera | Smart Parking</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root{
      --bg:#090b0f;
      --bg-2:#10141c;
      --card:#141923;
      --card-hi:#19202d;
      --border:rgba(255,255,255,0.09);
      --border-strong:rgba(245,184,0,0.42);
      --gold:#f5b800;
      --gold-hi:#ffd23f;
      --gold-dim:rgba(245,184,0,0.14);
      --text:#f4f7fb;
      --muted:#95a2b8;
      --green:#22c55e;
      --green-soft:rgba(34,197,94,0.14);
      --green-border:rgba(34,197,94,0.45);
      --red:#ef4444;
      --red-soft:rgba(239,68,68,0.14);
      --red-border:rgba(239,68,68,0.45);
      --amber:#f59e0b;
      --amber-soft:rgba(245,158,11,0.15);
      --amber-border:rgba(245,158,11,0.45);
      --purple:#a855f7;
      --blue:#3b82f6;
      --font-display:"Barlow Condensed","Barlow","Segoe UI",Arial,sans-serif;
      --font-body:"Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
      --font-mono:"JetBrains Mono","Cascadia Mono",Consolas,monospace;
    }
    *{box-sizing:border-box;}
    html{scroll-behavior:smooth;}
    body{
      margin:0;
      min-height:100vh;
      font-family:var(--font-body);
      color:var(--text);
      line-height:1.45;
      background-color:var(--bg);
      background-image:
        radial-gradient(ellipse 90% 45% at 50% -10%, rgba(245,184,0,0.13), transparent 65%),
        radial-gradient(ellipse 55% 40% at 92% 18%, rgba(56,189,248,0.06), transparent 60%),
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
      background-size:100% 100%, 100% 100%, 44px 44px, 44px 44px;
      background-attachment:fixed;
    }
    @keyframes fadeUp{
      from{opacity:0;transform:translateY(14px);}
      to{opacity:1;transform:translateY(0);}
    }
    @keyframes pulseRing{
      0%{transform:scale(0.85);opacity:0.9;}
      70%{transform:scale(2.15);opacity:0;}
      100%{transform:scale(2.15);opacity:0;}
    }
    @keyframes beamSweep{
      0%{transform:translateX(-120%) skewX(-22deg);}
      100%{transform:translateX(220%) skewX(-22deg);}
    }
    @keyframes valuePop{
      0%{color:var(--gold-hi);text-shadow:0 0 14px rgba(245,184,0,0.55);}
      100%{color:var(--text);text-shadow:none;}
    }
    @keyframes subtleFloat{
      0%,100%{transform:translateY(0);}
      50%{transform:translateY(-2px);}
    }
    /* Sticky Obsidian Glass Navbar */
    .topbar{
      position:sticky;
      top:0;
      z-index:40;
      background:rgba(10,12,16,0.82);
      backdrop-filter:blur(14px);
      -webkit-backdrop-filter:blur(14px);
      border-bottom:1px solid rgba(255,255,255,0.08);
      padding:12px 16px;
    }
    .topbar::after{
      content:"";
      position:absolute;
      left:0;right:0;bottom:-1px;height:1px;
      background:linear-gradient(90deg,transparent 0%,rgba(245,184,0,0.55) 50%,transparent 100%);
      opacity:0.65;
    }
    .topbar-inner{
      max-width:1120px;margin:0 auto;
      display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
    }
    .brand{display:flex;align-items:center;gap:11px;text-decoration:none;color:var(--text);}
    .logo-mark{
      width:36px;height:36px;border-radius:8px;
      background:linear-gradient(145deg,#ffd23f 0%,#f5b800 55%,#d49b00 100%);
      color:#0b0d11;
      font-family:var(--font-display);
      font-weight:800;font-size:23px;line-height:1;
      display:flex;align-items:center;justify-content:center;
      box-shadow:0 0 0 1px rgba(255,255,255,0.2) inset, 0 4px 16px rgba(245,184,0,0.28);
      flex:0 0 auto;
    }
    .brand-text h1{
      margin:0;
      font-family:var(--font-display);
      font-size:21px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;line-height:1.05;
    }
    .brand-sub{
      font-size:11px;font-weight:600;color:var(--gold);letter-spacing:1.5px;text-transform:uppercase;
    }
    .nav{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
    .nav a{
      position:relative;
      color:#c5cfdf;text-decoration:none;
      font-size:13.5px;font-weight:600;letter-spacing:0.3px;
      padding:8px 12px;border-radius:8px;
      border:1px solid transparent;white-space:nowrap;
      transition:color .18s ease, background .18s ease, border-color .18s ease, transform .18s ease;
    }
    .nav a:hover{color:#fff;background:rgba(255,255,255,0.06);}
    .nav a.active{
      color:var(--gold-hi);
      background:rgba(245,184,0,0.10);
      border-color:rgba(245,184,0,0.32);
    }
    .nav a.nav-admin{
      background:var(--gold);color:#0b0d11;font-weight:700;border-color:var(--gold);
      padding:8px 14px;
      box-shadow:0 2px 12px rgba(245,184,0,0.25);
    }
    .nav a.nav-admin:hover{background:var(--gold-hi);color:#0b0d11;transform:translateY(-1px);}
    .wrap{max-width:1120px;margin:22px auto 40px;padding:0 16px;}
    .wrap-narrow{max-width:680px;}
    .anim-in{opacity:0;animation:fadeUp .52s cubic-bezier(.22,1,.36,1) forwards;}
    .delay-1{animation-delay:.06s;}
    .delay-2{animation-delay:.13s;}
    .delay-3{animation-delay:.20s;}
    .delay-4{animation-delay:.27s;}
    /* Cards */
    .card{
      position:relative;
      background:linear-gradient(180deg,rgba(24,30,42,0.94) 0%,rgba(16,20,28,0.96) 100%);
      border:1px solid var(--border);
      border-radius:16px;
      padding:20px;
      margin-bottom:16px;
      box-shadow:0 14px 36px rgba(0,0,0,0.42), 0 1px 0 rgba(255,255,255,0.05) inset;
      transition:border-color .22s ease, transform .22s ease;
    }
    .card:hover{border-color:rgba(255,255,255,0.16);}
    .card-head{
      display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;
      margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,0.07);
    }
    .card h3{
      margin:0;
      font-family:var(--font-display);
      font-size:19px;font-weight:700;letter-spacing:0.8px;text-transform:uppercase;color:#fff;
      display:flex;align-items:center;gap:8px;
    }
    .card h3::before{
      content:"";width:4px;height:16px;border-radius:2px;background:var(--gold);
      box-shadow:0 0 10px rgba(245,184,0,0.45);
    }
    .muted{color:var(--muted);font-size:13.5px;margin:10px 0 0;}
    /* Pills with Live Beacon */
    .pill{
      display:inline-flex;align-items:center;gap:7px;
      padding:5px 11px;border-radius:999px;
      font-size:11.5px;font-weight:700;letter-spacing:0.55px;text-transform:uppercase;
      background:rgba(255,255,255,0.06);color:#dce3ee;border:1px solid rgba(255,255,255,0.10);
      white-space:nowrap;
    }
    .pill-dot{
      position:relative;width:8px;height:8px;border-radius:50%;background:currentColor;flex:0 0 auto;
    }
    .pill-live{background:var(--green-soft);color:#4ade80;border-color:var(--green-border);}
    .pill-live .pill-dot::after{
      content:"";position:absolute;inset:0;border-radius:50%;background:currentColor;
      animation:pulseRing 1.9s cubic-bezier(.2,.8,.3,1) infinite;
    }
    .pill-low{background:var(--green-soft);color:#4ade80;border-color:var(--green-border);}
    .pill-med{background:var(--amber-soft);color:#fbbf24;border-color:var(--amber-border);}
    .pill-high,.pill-err{background:var(--red-soft);color:#f87171;border-color:var(--red-border);}
    .pill-gold{background:var(--gold-dim);color:var(--gold-hi);border-color:var(--border-strong);}
    /* Tactile Buttons */
    .btn{
      position:relative;overflow:hidden;
      display:inline-flex;align-items:center;justify-content:center;gap:8px;
      padding:12px 20px;border:0;border-radius:10px;
      background:linear-gradient(135deg,#ffd23f 0%,#f5b800 55%,#e0a400 100%);
      color:#0a0c10;font-family:var(--font-body);font-size:14.5px;font-weight:700;
      letter-spacing:0.35px;text-decoration:none;cursor:pointer;min-height:46px;white-space:nowrap;
      box-shadow:0 6px 20px rgba(245,184,0,0.22), 0 1px 0 rgba(255,255,255,0.45) inset;
      transition:transform .16s ease, box-shadow .2s ease, filter .2s ease;
    }
    .btn::after{
      content:"";position:absolute;top:0;bottom:0;left:0;width:45%;
      background:linear-gradient(90deg,transparent,rgba(255,255,255,0.45),transparent);
      transform:translateX(-160%) skewX(-22deg);
    }
    .btn:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(245,184,0,0.34);filter:brightness(1.05);}
    .btn:hover::after{animation:beamSweep .72s ease;}
    .btn:active{transform:translateY(0) scale(0.985);}
    .btn-ghost{
      background:rgba(255,255,255,0.06);color:#f1f5f9;
      border:1px solid rgba(255,255,255,0.16);
      box-shadow:none;
    }
    .btn-ghost::after{display:none;}
    .btn-ghost:hover{background:rgba(255,255,255,0.12);border-color:rgba(245,184,0,0.45);color:var(--gold-hi);box-shadow:none;}
    .btn-success{
      background:linear-gradient(135deg,#34d399 0%,#16a34a 100%);
      color:#04150a;
      box-shadow:0 6px 20px rgba(34,197,94,0.24), 0 1px 0 rgba(255,255,255,0.35) inset;
    }
    .btn-success:hover{box-shadow:0 10px 26px rgba(34,197,94,0.36);}
    .btn-row{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px;}
    /* Inputs */
    select,input{
      font-family:var(--font-body);font-size:16px;padding:12px 14px;border-radius:10px;
      border:1px solid rgba(255,255,255,0.14);background:#0c0f15;color:#fff;width:100%;min-height:46px;
      transition:border-color .18s ease, box-shadow .18s ease;
    }
    select option{background:#12161f;color:#fff;}
    input::placeholder{color:#66758c;}
    select:focus,input:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(245,184,0,0.20);}
    label{display:block;font-size:12px;font-weight:700;color:var(--gold);letter-spacing:0.9px;text-transform:uppercase;margin:0 0 7px;}
    .val-flash{animation:valuePop .65s ease;}
    .hazard-line{
      height:4px;width:100%;border-radius:2px;margin-top:10px;opacity:0.75;
      background:repeating-linear-gradient(-45deg,#f5b800,#f5b800 8px,#0a0c10 8px,#0a0c10 16px);
    }
    @media(max-width:640px){
      .wrap{padding:0 10px;margin-top:14px;}
      .card{padding:15px;}
      .nav a{font-size:12.5px;padding:6px 9px;}
      .nav a.nav-admin{padding:6px 11px;}
      .brand-text h1{font-size:18px;}
    }
    @media(prefers-reduced-motion:reduce){
      *,*::before,*::after{animation-duration:0.01ms !important;animation-iteration-count:1 !important;transition-duration:0.01ms !important;}
    }
    .page-head{margin-bottom:16px;}
    .page-head h2{
      margin:0;font-family:var(--font-display);font-size:32px;font-weight:800;
      letter-spacing:0.6px;text-transform:uppercase;color:#fff;
    }
    .page-head h2 span{color:var(--gold);}
    .page-head p{margin:4px 0 0;color:var(--muted);font-size:14px;}
    .video-box{
      position:relative;margin:14px 0;border-radius:14px;overflow:hidden;
      background:#06080c;border:1px solid rgba(255,255,255,0.12);
      box-shadow:0 12px 30px rgba(0,0,0,0.55) inset;
    }
    video{display:block;width:100%;aspect-ratio:4/3;max-height:360px;object-fit:cover;background:#06080c;}
    .reticle{position:absolute;inset:18% 20%;pointer-events:none;transition:opacity .25s ease;}
    .corner{position:absolute;width:28px;height:28px;border:3px solid var(--gold);border-radius:4px;box-shadow:0 0 12px rgba(245,184,0,0.55);}
    .c-tl{top:0;left:0;border-right:0;border-bottom:0;}
    .c-tr{top:0;right:0;border-left:0;border-bottom:0;}
    .c-bl{bottom:0;left:0;border-right:0;border-top:0;}
    .c-br{bottom:0;right:0;border-left:0;border-top:0;}
    @keyframes scanLaser{
      0%{top:4%;opacity:0.95;}
      50%{top:92%;opacity:0.95;}
      100%{top:4%;opacity:0.95;}
    }
    .scan-laser{
      display:none;position:absolute;left:4%;right:4%;height:2px;
      background:linear-gradient(90deg,transparent,var(--gold-hi),var(--gold),var(--gold-hi),transparent);
      box-shadow:0 0 14px var(--gold);
    }
    .video-box.scanning .scan-laser{display:block;animation:scanLaser 2.2s ease-in-out infinite;}
    .video-box.ok .corner{border-color:#22c55e;box-shadow:0 0 16px rgba(34,197,94,0.75);}
    .cam-actions{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px;}
    .status-box{
      margin:14px 0 0;padding:12px 14px;border-radius:10px;font-size:13.5px;font-weight:500;
      border:1px solid rgba(255,255,255,0.10);background:#0c0f15;color:#dce3ee;word-break:break-word;
      transition:background .25s ease, border-color .25s ease, color .25s ease;
    }
    .status-ok{background:var(--green-soft);border-color:var(--green-border);color:#86efac;font-weight:600;}
    .status-err{background:var(--red-soft);border-color:var(--red-border);color:#fca5a5;font-weight:600;}
    .status-warn{background:var(--amber-soft);border-color:var(--amber-border);color:#fde68a;font-weight:600;}
    .manual-row{display:flex;gap:10px;align-items:stretch;}
    .manual-row input{flex:1 1 auto;min-width:0;font-family:var(--font-mono);letter-spacing:1px;text-transform:uppercase;}
    .manual-row button{flex:0 0 auto;}
    @media(max-width:480px){
      .cam-actions{grid-template-columns:1fr;}
      .manual-row{flex-direction:column;}
      .manual-row button{width:100%;}
    }
  </style>
  <script src="https://cdn.jsdelivr.net/npm/jsqr/dist/jsQR.js"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="/">
        <span class="logo-mark" aria-hidden="true">P</span>
        <span class="brand-text">
          <h1>Smart Parking</h1>
          <div class="brand-sub">Executive Valet Console</div>
        </span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="/">Overview</a>
        <a class="active" href="/scan">Gate Camera</a>
        <a href="/my-parking">My Parking</a>
        <a class="nav-admin" href="/admin/login">Admin Login</a>
      </nav>
    </div>
  </header>
  <main class="wrap wrap-narrow">
    <div class="page-head anim-in delay-1">
      <h2>Gate <span>Camera Scanner</span></h2>
      <p>Operator / gate-phone page only. Scan the vehicle QR at entry or exit; drivers use My Parking separately to view and pay the prepared exit fee.</p>
      <div class="hazard-line" aria-hidden="true"></div>
    </div>

    <section class="card anim-in delay-2">
      <div class="card-head">
        <h3>Live Camera Gate</h3>
        <span id="cam-pill" class="pill"><span class="pill-dot"></span>Standby</span>
      </div>
      <label for="gate">Scan purpose</label>
      <select id="gate">
        <option value="entry">Entrance</option>
        <option value="exit">Exit</option>
      </select>
      <div id="vbox" class="video-box">
        <video id="video" playsinline muted autoplay></video>
        <canvas id="canvas" hidden></canvas>
        <div class="reticle" aria-hidden="true">
          <div class="corner c-tl"></div>
          <div class="corner c-tr"></div>
          <div class="corner c-bl"></div>
          <div class="corner c-br"></div>
          <div class="scan-laser"></div>
        </div>
      </div>
      <div class="cam-actions">
        <button id="start" class="btn btn-success" type="button">Start phone camera</button>
        <button id="stop" class="btn btn-ghost" type="button">Stop camera</button>
      </div>
      <p id="status" class="status-box" aria-live="polite">Choose entrance or exit, then start the camera.</p>
    </section>

    <section class="card anim-in delay-3">
      <div class="card-head">
        <h3>Manual Vehicle ID</h3>
        <span class="pill pill-gold">Testing Fallback</span>
      </div>
      <p class="muted" style="margin:0 0 12px;">Enter the vehicle ID printed in your QR code (CAR001 to CAR004).</p>
      <div class="manual-row">
        <input id="manual" placeholder="CAR001 to CAR004" autocomplete="off" autocapitalize="characters">
        <button id="submit" class="btn" type="button">Submit vehicle ID</button>
      </div>
    </section>
  </main>

  <script>
    const video = document.getElementById("video");
    const vbox = document.getElementById("vbox");
    const camPill = document.getElementById("cam-pill");
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const statusEl = document.getElementById("status");
    let stream = null, detector = null, scanning = false, busy = false, timer = null;
    let cameraStartInProgress = false;
    let cameraStartCancelled = false;
    const csrf = {{ csrf_token|tojson }};

    function setStatus(msg, kind) {
      statusEl.textContent = msg;
      statusEl.className = kind ? ("status-box status-" + kind) : "status-box";
      vbox.classList.toggle("ok", kind === "ok");
    }

    function setCamBadge(label, cls) {
      camPill.innerHTML = '<span class="pill-dot"></span>' + label;
      camPill.className = cls;
    }

    async function submitId(id) {
      if (busy) return;
      if (!id) {
        setStatus("Enter a vehicle ID first (CAR001 to CAR004).", "warn");
        return;
      }
      busy = true;
      setStatus("Submitting " + id + "...", "");
      try {
        const r = await fetch("/scan/" + document.getElementById("gate").value, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
          body: JSON.stringify({ vehicle_id: id })
        });
        const t = await r.text();
        setStatus((r.ok ? "Success: " : "Unable to process: ") + t, r.ok ? "ok" : "err");
      } catch (e) {
        setStatus("Network error: " + e.message, "err");
      } finally {
        busy = false;
      }
    }

    async function stop(cancelPendingStart = true) {
      if (cancelPendingStart && cameraStartInProgress) cameraStartCancelled = true;
      scanning = false;
      vbox.classList.remove("scanning");
      setCamBadge("Standby", "pill");
      if (timer) { clearTimeout(timer); timer = null; }
      if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
      video.srcObject = null;
    }

    function handleDecoded(text) {
      const raw = (text || "").trim().toUpperCase();
      if (/^CAR00[1-4]$/.test(raw)) {
        stop().then(() => submitId(raw));
        return true;
      }
      setStatus("QR detected (" + raw + "), but ID is not CAR001-CAR004.", "warn");
      return false;
    }

    document.getElementById("start").onclick = async () => {
      if (cameraStartInProgress) return;
      if (!window.isSecureContext) {
        setStatus("Camera access requires HTTPS (or localhost). Open this page using a trusted HTTPS address on your phone.", "warn");
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Camera API unavailable in this browser. Open in Safari or Chrome over HTTPS.", "warn");
        return;
      }
      const hasNative = ("BarcodeDetector" in window);
      const hasJsQR = (typeof window.jsQR === "function");
      if (!hasNative && !hasJsQR) {
        setStatus("QR decoder failed to load. Check internet connection or use the manual test field.", "warn");
        return;
      }

      cameraStartInProgress = true;
      cameraStartCancelled = false;
      let acquiredStream = null;
      try {
        await stop(false);
        detector = hasNative ? new BarcodeDetector({ formats: ["qr_code"] }) : null;
        acquiredStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false });
        if (cameraStartCancelled) {
          acquiredStream.getTracks().forEach(t => t.stop());
          return;
        }
        stream = acquiredStream;
        video.srcObject = stream;
        await video.play();
        if (cameraStartCancelled) {
          await stop(false);
          return;
        }
        scanning = true;
        vbox.classList.remove("ok");
        vbox.classList.add("scanning");
        setCamBadge("Scanning", "pill pill-live");
        setStatus("Camera active (" + (detector ? "native" : "jsQR") + "). Hold the QR code inside the brackets.", "");
        const tick = async () => {
          if (!scanning || busy) return;
          if (video.readyState >= 2 && video.videoWidth > 0) {
            try {
              if (detector) {
                const codes = await detector.detect(video);
                if (codes.length && handleDecoded(codes[0].rawValue)) return;
              } else {
                const scale = Math.min(1, 480 / video.videoWidth);
                const w = Math.floor(video.videoWidth * scale);
                const h = Math.floor(video.videoHeight * scale);
                if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
                ctx.drawImage(video, 0, 0, w, h);
                const img = ctx.getImageData(0, 0, w, h);
                const code = window.jsQR(img.data, img.width, img.height, { inversionAttempts: "attemptBoth" });
                if (code && code.data && handleDecoded(code.data)) return;
              }
            } catch (e) {}
          }
          if (scanning) timer = setTimeout(tick, 180);
        };
        tick();
      } catch (e) {
        if (acquiredStream && acquiredStream !== stream) {
          acquiredStream.getTracks().forEach(t => t.stop());
        }
        if (!cameraStartCancelled) {
          setCamBadge("Error", "pill pill-err");
          setStatus("Could not start camera: " + e.message, "err");
        }
      } finally {
        cameraStartInProgress = false;
      }
    };

    document.getElementById("stop").onclick = () => {
      stop();
      setStatus("Camera stopped. Choose entrance or exit to scan again.", "");
    };
    const submitManual = () => submitId(document.getElementById("manual").value.trim().toUpperCase());
    document.getElementById("submit").onclick = submitManual;
    document.getElementById("manual").addEventListener("keydown", e => {
      if (e.key === "Enter") { e.preventDefault(); submitManual(); }
    });
    window.addEventListener("pagehide", stop);
  </script>
</body>
</html>
"""

MY_PARKING_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="theme-patch" content="stage5-obsidian-gold">
  <meta name="csrf-token" content="{{ csrf_token }}">
  <title>My Parking | Smart Parking</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
   <style>
    :root{
      --bg:#090b0f;
      --bg-2:#10141c;
      --card:#141923;
      --card-hi:#19202d;
      --border:rgba(255,255,255,0.09);
      --border-strong:rgba(245,184,0,0.42);
      --gold:#f5b800;
      --gold-hi:#ffd23f;
      --gold-dim:rgba(245,184,0,0.14);
      --text:#f4f7fb;
      --muted:#95a2b8;
      --green:#22c55e;
      --green-soft:rgba(34,197,94,0.14);
      --green-border:rgba(34,197,94,0.45);
      --red:#ef4444;
      --red-soft:rgba(239,68,68,0.14);
      --red-border:rgba(239,68,68,0.45);
      --amber:#f59e0b;
      --amber-soft:rgba(245,158,11,0.15);
      --amber-border:rgba(245,158,11,0.45);
      --purple:#a855f7;
      --blue:#3b82f6;
      --font-display:"Barlow Condensed","Barlow","Segoe UI",Arial,sans-serif;
      --font-body:"Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
      --font-mono:"JetBrains Mono","Cascadia Mono",Consolas,monospace;
    }
    *{box-sizing:border-box;}
    [hidden]{display:none !important;}
    html{scroll-behavior:smooth;}
    body{
      margin:0;
      min-height:100vh;
      font-family:var(--font-body);
      color:var(--text);
      line-height:1.45;
      background-color:var(--bg);
      background-image:
        radial-gradient(ellipse 90% 45% at 50% -10%, rgba(245,184,0,0.13), transparent 65%),
        radial-gradient(ellipse 55% 40% at 92% 18%, rgba(56,189,248,0.06), transparent 60%),
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
      background-size:100% 100%, 100% 100%, 44px 44px, 44px 44px;
      background-attachment:fixed;
    }
    @keyframes fadeUp{
      from{opacity:0;transform:translateY(14px);}
      to{opacity:1;transform:translateY(0);}
    }
    @keyframes pulseRing{
      0%{transform:scale(0.85);opacity:0.9;}
      70%{transform:scale(2.15);opacity:0;}
      100%{transform:scale(2.15);opacity:0;}
    }
    @keyframes beamSweep{
      0%{transform:translateX(-120%) skewX(-22deg);}
      100%{transform:translateX(220%) skewX(-22deg);}
    }
    /* Sticky Obsidian Glass Navbar */
    .topbar{
      position:sticky;
      top:0;
      z-index:40;
      background:rgba(10,12,16,0.82);
      backdrop-filter:blur(14px);
      -webkit-backdrop-filter:blur(14px);
      border-bottom:1px solid rgba(255,255,255,0.08);
      padding:12px 16px;
    }
    .topbar::after{
      content:"";
      position:absolute;
      left:0;right:0;bottom:-1px;height:1px;
      background:linear-gradient(90deg,transparent 0%,rgba(245,184,0,0.55) 50%,transparent 100%);
      opacity:0.65;
    }
    .topbar-inner{
      max-width:1120px;margin:0 auto;
      display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
    }
    .brand{display:flex;align-items:center;gap:11px;text-decoration:none;color:var(--text);}
    .logo-mark{
      width:36px;height:36px;border-radius:8px;
      background:linear-gradient(145deg,#ffd23f 0%,#f5b800 55%,#d49b00 100%);
      color:#0b0d11;
      font-family:var(--font-display);
      font-weight:800;font-size:23px;line-height:1;
      display:flex;align-items:center;justify-content:center;
      box-shadow:0 0 0 1px rgba(255,255,255,0.2) inset, 0 4px 16px rgba(245,184,0,0.28);
      flex:0 0 auto;
    }
    .brand-text h1{
      margin:0;
      font-family:var(--font-display);
      font-size:21px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;line-height:1.05;
    }
    .brand-sub{
      font-size:11px;font-weight:600;color:var(--gold);letter-spacing:1.5px;text-transform:uppercase;
    }
    .nav{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
    .nav a{
      position:relative;
      color:#c5cfdf;text-decoration:none;
      font-size:13.5px;font-weight:600;letter-spacing:0.3px;
      padding:8px 12px;border-radius:8px;
      border:1px solid transparent;white-space:nowrap;
      transition:color .18s ease, background .18s ease, border-color .18s ease, transform .18s ease;
    }
    .nav a:hover{color:#fff;background:rgba(255,255,255,0.06);}
    .nav a.active{
      color:var(--gold-hi);
      background:rgba(245,184,0,0.10);
      border-color:rgba(245,184,0,0.32);
    }
    .nav a.nav-admin{
      background:var(--gold);color:#0b0d11;font-weight:700;border-color:var(--gold);
      padding:8px 14px;
      box-shadow:0 2px 12px rgba(245,184,0,0.25);
    }
    .nav a.nav-admin:hover{background:var(--gold-hi);color:#0b0d11;transform:translateY(-1px);}
    .wrap{max-width:1120px;margin:22px auto 40px;padding:0 16px;}
    .wrap-narrow{max-width:680px;}
    .anim-in{opacity:0;animation:fadeUp .52s cubic-bezier(.22,1,.36,1) forwards;}
    .delay-1{animation-delay:.06s;}
    .delay-2{animation-delay:.13s;}
    .page-head{margin-bottom:16px;}
    .page-head h2{
      margin:0;font-family:var(--font-display);font-size:32px;font-weight:800;
      letter-spacing:0.6px;text-transform:uppercase;color:#fff;
    }
    .page-head h2 span{color:var(--gold);}
    .page-head p{margin:4px 0 0;color:var(--muted);font-size:14px;}
    .hazard-line{
      height:4px;width:100%;border-radius:2px;margin-top:10px;opacity:0.75;
      background:repeating-linear-gradient(-45deg,#f5b800,#f5b800 8px,#0a0c10 8px,#0a0c10 16px);
    }
    /* Card */
    .card{
      position:relative;
      background:linear-gradient(180deg,rgba(24,30,42,0.94) 0%,rgba(16,20,28,0.96) 100%);
      border:1px solid var(--border);
      border-radius:16px;
      padding:20px;
      margin-bottom:16px;
      box-shadow:0 14px 36px rgba(0,0,0,0.42), 0 1px 0 rgba(255,255,255,0.05) inset;
      transition:border-color .22s ease, transform .22s ease;
    }
    .card:hover{border-color:rgba(255,255,255,0.16);}
    .card-head{
      display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;
      margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,0.07);
    }
    .card h3{
      margin:0;
      font-family:var(--font-display);
      font-size:19px;font-weight:700;letter-spacing:0.8px;text-transform:uppercase;color:#fff;
      display:flex;align-items:center;gap:8px;
    }
    .card h3::before{
      content:"";width:4px;height:16px;border-radius:2px;background:var(--gold);
      box-shadow:0 0 10px rgba(245,184,0,0.45);
    }
    /* Live Pill */
    .pill{
      display:inline-flex;align-items:center;gap:7px;
      padding:5px 11px;border-radius:999px;
      font-size:11.5px;font-weight:700;letter-spacing:0.55px;text-transform:uppercase;
      background:rgba(255,255,255,0.06);color:#dce3ee;border:1px solid rgba(255,255,255,0.10);
      white-space:nowrap;
    }
    .pill-dot{position:relative;width:8px;height:8px;border-radius:50%;background:currentColor;flex:0 0 auto;}
    .pill-live{background:var(--green-soft);color:#4ade80;border-color:var(--green-border);}
    .pill-live .pill-dot::after{
      content:"";position:absolute;inset:0;border-radius:50%;background:currentColor;
      animation:pulseRing 1.9s cubic-bezier(.2,.8,.3,1) infinite;
    }
    /* Form & Button */
    label{display:block;font-size:12px;font-weight:700;color:var(--gold);letter-spacing:0.9px;text-transform:uppercase;margin:0 0 7px;}
    input{
      font-family:var(--font-mono);font-size:16px;padding:12px 14px;border-radius:10px;
      border:1px solid rgba(255,255,255,0.14);background:#0c0f15;color:#fff;width:100%;min-height:46px;
      letter-spacing:1px;text-transform:uppercase;
      transition:border-color .18s ease, box-shadow .18s ease;
    }
    input::placeholder{color:#66758c;letter-spacing:0.3px;text-transform:none;}
    input:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(245,184,0,0.20);}
    .lookup-row{display:flex;gap:10px;align-items:stretch;}
    .lookup-row input{flex:1 1 auto;min-width:0;}
    .lookup-row button{flex:0 0 auto;}
    .btn{
      position:relative;overflow:hidden;
      display:inline-flex;align-items:center;justify-content:center;gap:8px;
      padding:12px 20px;border:0;border-radius:10px;
      background:linear-gradient(135deg,#ffd23f 0%,#f5b800 55%,#e0a400 100%);
      color:#0a0c10;font-family:var(--font-body);font-size:14.5px;font-weight:700;
      letter-spacing:0.35px;text-decoration:none;cursor:pointer;min-height:46px;white-space:nowrap;
      box-shadow:0 6px 20px rgba(245,184,0,0.22), 0 1px 0 rgba(255,255,255,0.45) inset;
      transition:transform .16s ease, box-shadow .2s ease, filter .2s ease;
    }
    .btn::after{
      content:"";position:absolute;top:0;bottom:0;left:0;width:45%;
      background:linear-gradient(90deg,transparent,rgba(255,255,255,0.45),transparent);
      transform:translateX(-160%) skewX(-22deg);
    }
    .btn:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(245,184,0,0.34);filter:brightness(1.05);}
    .btn:hover::after{animation:beamSweep .72s ease;}
    .btn:active{transform:translateY(0) scale(0.985);}
    /* Valet Pass Ticket */
    #result{margin-top:16px;}
    .ticket{
      border-radius:14px;overflow:hidden;
      background:linear-gradient(180deg,rgba(14,19,29,0.96),rgba(10,13,20,0.98));
      border:1px solid rgba(245,184,0,0.28);
      box-shadow:0 12px 30px rgba(0,0,0,0.45);
      animation:fadeUp .35s ease;
    }
    .ticket-top{
      display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
      padding:16px 18px;
      background:radial-gradient(ellipse 80% 120% at 0% 0%,rgba(245,184,0,0.14),transparent 65%), rgba(255,255,255,0.02);
      border-bottom:1px dashed rgba(255,255,255,0.14);
    }
    .ticket-vid{
      font-family:var(--font-mono);font-size:26px;font-weight:700;letter-spacing:1.4px;color:#fff;line-height:1.1;
    }
    .ticket-sub{
      margin-top:4px;font-size:12px;font-weight:700;letter-spacing:0.9px;text-transform:uppercase;color:var(--gold);
    }
    .fee-box{
      text-align:right;padding:8px 14px;border-radius:10px;
      background:rgba(245,184,0,0.09);border:1px solid rgba(245,184,0,0.34);
    }
    .fee-label{
      font-size:10.5px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--muted);
    }
    .fee-amt{
      font-family:var(--font-mono);font-size:20px;font-weight:700;color:var(--gold-hi);line-height:1.2;
    }
    /* Progress Stepper */
    .stepper{
      display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;
      padding:14px 18px;border-bottom:1px solid rgba(255,255,255,0.07);
      background:rgba(0,0,0,0.22);
    }
    .step{font-size:11.5px;font-weight:700;letter-spacing:0.5px;text-transform:uppercase;color:#64748b;}
    .step-bar{height:5px;border-radius:999px;background:rgba(255,255,255,0.10);margin-bottom:6px;}
    .step.done{color:#4ade80;}
    .step.done .step-bar{background:var(--green);box-shadow:0 0 10px rgba(34,197,94,0.45);}
    .step.now{color:var(--gold-hi);}
    .step.now .step-bar{background:var(--gold);box-shadow:0 0 10px rgba(245,184,0,0.5);}
    .step.cancelled{color:#f87171;}
    .step.cancelled .step-bar{background:var(--red);box-shadow:0 0 10px rgba(239,68,68,0.45);}
    /* Details Rows */
    .ticket-body{padding:6px 18px 12px;}
    .row{
      display:flex;align-items:center;justify-content:space-between;gap:12px;
      padding:10px 0;border-bottom:1px solid rgba(255,255,255,0.06);font-size:13.5px;
    }
    .row:last-child{border-bottom:0;}
    .row b{
      font-size:11.5px;font-weight:700;letter-spacing:0.75px;text-transform:uppercase;color:var(--muted);flex:0 0 auto;
    }
    .row .val{font-family:var(--font-mono);color:#eef2f7;text-align:right;word-break:break-word;}
    /* Status & Payment Badges */
    .badge{
      display:inline-flex;align-items:center;padding:3px 10px;border-radius:999px;
      font-family:var(--font-mono);font-size:11px;font-weight:700;letter-spacing:0.45px;
      border:1px solid rgba(255,255,255,0.14);background:rgba(255,255,255,0.07);color:#e2e8f0;
    }
    .pay-PAID,.st-COMPLETED{background:var(--green-soft);color:#86efac;border-color:var(--green-border);}
    .pay-UNPAID,.st-PAYMENT_PENDING{background:var(--amber-soft);color:#fde68a;border-color:var(--amber-border);}
    .st-ACTIVE{background:rgba(59,130,246,0.16);color:#93c5fd;border-color:rgba(59,130,246,0.45);}
    .st-EXIT_AUTHORIZED{background:rgba(168,85,247,0.16);color:#d8b4fe;border-color:rgba(168,85,247,0.45);}
    .st-CANCELLED{background:var(--red-soft);color:#fca5a5;border-color:var(--red-border);}
    .pay-panel{
      margin:0 18px 16px;padding:14px;border-radius:12px;
      background:linear-gradient(135deg,rgba(245,184,0,.11),rgba(245,184,0,.035));
      border:1px solid rgba(245,184,0,.30);
    }
    .pay-panel p{margin:0 0 10px;color:#cbd5e1;font-size:12.5px;line-height:1.5;}
    .pay-button{width:100%;}
    .pay-button:disabled{cursor:wait;opacity:.65;transform:none;filter:none;}
    /* Messages */
    .note{margin:12px 0 0;color:var(--muted);font-size:13px;line-height:1.5;}
    .error{
      margin:12px 0 0;padding:11px 14px;border-radius:10px;font-size:13.5px;font-weight:600;
      background:var(--red-soft);border:1px solid var(--red-border);color:#fca5a5;
    }
    @media(max-width:640px){
      .wrap{padding:0 10px;margin-top:14px;}
      .card{padding:15px;}
      .nav a{font-size:12.5px;padding:6px 9px;}
      .nav a.nav-admin{padding:6px 11px;}
      .brand-text h1{font-size:18px;}
    }
    @media(max-width:520px){
      .lookup-row{flex-direction:column;}
      .lookup-row button{width:100%;}
      .fee-box{text-align:left;width:100%;}
      .row{flex-direction:column;align-items:flex-start;gap:3px;}
      .row .val{text-align:left;}
    }
    @media(prefers-reduced-motion:reduce){
      *,*::before,*::after{animation-duration:0.01ms !important;animation-iteration-count:1 !important;transition-duration:0.01ms !important;}
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="/">
        <span class="logo-mark" aria-hidden="true">P</span>
        <span class="brand-text">
          <h1>Smart Parking</h1>
          <div class="brand-sub">Executive Valet Console</div>
        </span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="/">Overview</a>
        <a class="active" href="/my-parking">My Parking</a>
        <a class="nav-admin" href="/admin/login">Admin Login</a>
      </nav>
    </div>
  </header>
  <main class="wrap wrap-narrow">
    <div class="page-head anim-in delay-1">
      <h2>My Parking <span>Pass</span></h2>
      <p>Enter your vehicle ID to view your parking pass, checkout fee, and simulated payment status.</p>
      <p class="muted" style="margin-top:6px;">The gate camera prepares the exit checkout separately. Pay Now appears here only after your session changes to PAYMENT_PENDING.</p>
      <div class="hazard-line" aria-hidden="true"></div>
    </div>

    <section class="card anim-in delay-2">
      <div class="card-head">
        <h3>Find Session</h3>
        <span id="poll-pill" class="pill pill-live" hidden><span class="pill-dot"></span>Live (3s)</span>
      </div>
      <form id="lookup-form">
        <label for="vid">Vehicle ID</label>
        <div class="lookup-row">
          <input id="vid" placeholder="CAR001 to CAR004" autocomplete="off" autocapitalize="characters">
          <button id="lookup" class="btn" type="submit">Find session</button>
        </div>
      </form>
      <div id="result" aria-live="polite"></div>
    </section>
  </main>

  <script>
    const OPEN_STATES = new Set(["ACTIVE", "PAYMENT_PENDING", "EXIT_AUTHORIZED"]);
    let pollTimer = null;
    let currentId = "";
    let paymentBusy = false;
    const csrfToken = document.querySelector('meta[name="csrf-token"]').content;

    function setPollBadge(active) {
      document.getElementById("poll-pill").hidden = !active;
    }

    function stopPolling() {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      setPollBadge(false);
    }

    function formatDuration(mins) {
      if (mins === null || mins === undefined) return "Not billed yet";
      const total = Number(mins);
      if (!Number.isFinite(total)) return "-";
      const hh = String(Math.floor(total / 60)).padStart(2, "0");
      const mm = String(Math.floor(total % 60)).padStart(2, "0");
      return hh + ":" + mm + " (" + total.toFixed(1) + " min)";
    }

    function makeRow(label, value, badgeClass) {
      const row = document.createElement("div");
      row.className = "row";
      const b = document.createElement("b");
      b.textContent = label;
      const span = document.createElement("span");
      span.className = badgeClass ? ("badge " + badgeClass) : "val";
      span.textContent = value;
      row.appendChild(b);
      row.appendChild(span);
      return row;
    }

    function makeStep(label, cls) {
      const s = document.createElement("div");
      s.className = "step " + cls;
      const bar = document.createElement("div");
      bar.className = "step-bar";
      const tx = document.createElement("span");
      tx.textContent = label;
      s.appendChild(bar);
      s.appendChild(tx);
      return s;
    }

    function renderMessage(text, cls) {
      const out = document.getElementById("result");
      out.textContent = "";
      const p = document.createElement("p");
      p.className = cls;
      p.textContent = text;
      out.appendChild(p);
    }

    function appendMessage(text, cls) {
      const out = document.getElementById("result");
      const p = document.createElement("p");
      p.className = cls;
      p.textContent = text;
      out.appendChild(p);
    }

    async function fetchSession(id, isBackground) {
      if (!id) {
        stopPolling();
        renderMessage("Please enter a vehicle ID (CAR001-CAR004).", "error");
        return;
      }
      if (isBackground && (document.hidden || paymentBusy)) return;
      const out = document.getElementById("result");
      if (!isBackground) {
        renderMessage("Retrieving valet pass...", "note");
      }
      try {
        const r = await fetch("/api/session/" + encodeURIComponent(id), { cache: "no-store" });
        const d = await r.json();
        if (id !== currentId) return;
        if (!r.ok) {
          stopPolling();
          renderMessage(d.error || "No session found.", "error");
          return;
        }

        const st = d.session_status || "";
        const ticket = document.createElement("div");
        ticket.className = "ticket";

        const top = document.createElement("div");
        top.className = "ticket-top";
        const left = document.createElement("div");
        const vidEl = document.createElement("div");
        vidEl.className = "ticket-vid";
        vidEl.textContent = d.vehicle_id || id;
        const subEl = document.createElement("div");
        subEl.className = "ticket-sub";
        subEl.textContent = d.bay_number !== null && d.bay_number !== undefined
          ? "Assigned Bay 0" + d.bay_number
          : "Bay Pending Assignment";
        left.appendChild(vidEl);
        left.appendChild(subEl);

        const feeBox = document.createElement("div");
        feeBox.className = "fee-box";
        const feeLab = document.createElement("div");
        feeLab.className = "fee-label";
        feeLab.textContent = "Parking Fee";
        const feeAmt = document.createElement("div");
        feeAmt.className = "fee-amt";
        feeAmt.textContent = d.parking_fee === null || d.parking_fee === undefined
          ? "Not Billed"
          : "RM " + Number(d.parking_fee).toFixed(2);
        feeBox.appendChild(feeLab);
        feeBox.appendChild(feeAmt);
        top.appendChild(left);
        top.appendChild(feeBox);
        ticket.appendChild(top);

        const stepper = document.createElement("div");
        stepper.className = "stepper";
        if (st === "CANCELLED") {
          stepper.appendChild(makeStep("Entered", "done"));
          stepper.appendChild(makeStep("Cancelled", "cancelled"));
          stepper.appendChild(makeStep("Closed", "cancelled"));
        } else if (st === "COMPLETED") {
          stepper.appendChild(makeStep("Parked", "done"));
          stepper.appendChild(makeStep("Paid", "done"));
          stepper.appendChild(makeStep("Exited", "done"));
        } else if (st === "EXIT_AUTHORIZED") {
          stepper.appendChild(makeStep("Parked", "done"));
          stepper.appendChild(makeStep("Paid", "done"));
          stepper.appendChild(makeStep("Ready to Exit", "now"));
        } else if (st === "PAYMENT_PENDING") {
          stepper.appendChild(makeStep("Parked", "done"));
          stepper.appendChild(makeStep("Pay Pending", "now"));
          stepper.appendChild(makeStep("Exit", ""));
        } else {
          stepper.appendChild(makeStep("Parked", "now"));
          stepper.appendChild(makeStep("Bill & Pay", ""));
          stepper.appendChild(makeStep("Exit", ""));
        }
        ticket.appendChild(stepper);

        const body = document.createElement("div");
        body.className = "ticket-body";
        body.appendChild(makeRow("Vehicle", d.vehicle_id || id));
        body.appendChild(makeRow("Bay", d.bay_number !== null && d.bay_number !== undefined ? String(d.bay_number) : "Pending assignment"));
        body.appendChild(makeRow("Entry", d.entry_time || "-"));
        body.appendChild(makeRow("Billing Cutoff", d.billing_time || "Not billed yet"));
        body.appendChild(makeRow("Paid At", d.payment_time || "Not paid yet"));
        body.appendChild(makeRow("Physical Exit", d.exit_time || "Not exited yet"));
        body.appendChild(makeRow("Duration", formatDuration(d.duration_minutes)));
        body.appendChild(makeRow("Fee", d.parking_fee === null || d.parking_fee === undefined ? "Not billed" : "RM " + Number(d.parking_fee).toFixed(2)));
        body.appendChild(makeRow("Payment", d.payment_status || "-", d.payment_status ? "pay-" + d.payment_status : ""));
        body.appendChild(makeRow("Status", st || "-", st ? "st-" + st : ""));
        ticket.appendChild(body);

        if (st === "PAYMENT_PENDING" && d.payment_status === "UNPAID" && d.session_id) {
          const payPanel = document.createElement("div");
          payPanel.className = "pay-panel";
          const payCopy = document.createElement("p");
          payCopy.textContent = "Confirm the simulated parking payment to authorize the exit gate. No real money will be charged.";
          const payButton = document.createElement("button");
          payButton.type = "button";
          payButton.className = "btn pay-button";
          payButton.id = "pay-now";
          payButton.textContent = "Pay Now · RM " + Number(d.parking_fee || 0).toFixed(2);
          payButton.addEventListener("click", () => payNow(d.session_id));
          payPanel.appendChild(payCopy);
          payPanel.appendChild(payButton);
          ticket.appendChild(payPanel);
        }

        const note = document.createElement("p");
        note.className = "note";
        if (st === "PAYMENT_PENDING") {
          note.textContent = "Your fee is ready. Use Pay Now above to confirm the simulated payment. Blynk V11 remains available as the admin backup.";
        } else if (st === "EXIT_AUTHORIZED") {
          note.textContent = "Payment confirmed. Exit is authorized; the bay remains occupied until the exit sensor confirms that the vehicle has cleared.";
        } else if (OPEN_STATES.has(st)) {
          note.textContent = "Auto-refreshing every 3 seconds while your session is active. Payment is simulated through the existing project workflow; no real bank payment is processed.";
        } else {
          note.textContent = "Payment is simulated through the existing project workflow. No real bank payment is processed.";
        }

        const frag = document.createDocumentFragment();
        frag.appendChild(ticket);
        frag.appendChild(note);
        out.textContent = "";
        out.appendChild(frag);

        if (OPEN_STATES.has(st)) {
          setPollBadge(true);
          if (!pollTimer) {
            pollTimer = setInterval(() => fetchSession(currentId, true), 3000);
          }
        } else {
          stopPolling();
        }
      } catch (e) {
        if (id !== currentId) return;
        if (!isBackground) {
          stopPolling();
          renderMessage("Unable to retrieve session.", "error");
        }
      }
    }

    async function payNow(sessionId) {
      if (paymentBusy || !currentId) return;
      const targetId = currentId;
      const button = document.getElementById("pay-now");
      if (!button) return;
      const originalText = button.textContent;

      paymentBusy = true;
      button.disabled = true;
      button.textContent = "Confirming payment...";
      try {
        const r = await fetch("/api/payment/" + encodeURIComponent(targetId), {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": csrfToken
          },
          body: JSON.stringify({ session_id: sessionId })
        });
        const contentType = (r.headers.get("content-type") || "").toLowerCase();
        const d = contentType.includes("application/json")
          ? await r.json()
          : { error: (await r.text()).trim() || ("HTTP " + r.status) };

        // Do not let a late response from the old vehicle overwrite a new lookup.
        if (targetId !== currentId) return;
        await fetchSession(targetId, false);
        if (!r.ok) {
          appendMessage(d.error || "Payment could not be confirmed.", "error");
        }
      } catch (e) {
        if (targetId !== currentId) return;
        if (document.getElementById("pay-now") === button) {
          button.disabled = false;
          button.textContent = originalText;
        }
        appendMessage("Payment request failed. Check your connection, then refresh the session.", "error");
      } finally {
        paymentBusy = false;
      }
    }

    document.getElementById("lookup-form").addEventListener("submit", e => {
      e.preventDefault();
      stopPolling();
      const input = document.getElementById("vid");
      currentId = input.value.trim().toUpperCase();
      input.value = currentId;
      fetchSession(currentId, false);
    });

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && currentId && pollTimer) fetchSession(currentId, true);
    });
    window.addEventListener("pagehide", stopPolling);
  </script>
</body>
</html>
"""

_TEMPLATE_CACHE = {}
_TEMPLATE_CACHE_LOCK = threading.Lock()


def render_cached_template(cache_key, source, **context):
    """Compile the large inline HTML templates once, then reuse the compiled template."""
    with _TEMPLATE_CACHE_LOCK:
        template = _TEMPLATE_CACHE.get(cache_key)
        if template is None:
            template = app.jinja_env.from_string(source)
            _TEMPLATE_CACHE[cache_key] = template
    app.update_template_context(context)
    return template.render(context)


@app.route("/")
def index():
    with lock:
        initial_bays = list(state["bays"])
    initial_vehicle_by_bay = {}
    for row in get_sessions():
        bay = row.get("bay_number")
        if bay in (1, 2, 3, 4) and row.get("session_status") in OPEN_STATES:
            initial_vehicle_by_bay[str(bay)] = row.get("vehicle_id", "")
    return render_cached_template(
        "driver_home", DRIVER_HOME_HTML,
        lambo_svg=LAMBO_SVG_HTML,
        initial_bays=initial_bays,
        initial_vehicle_by_bay=initial_vehicle_by_bay,
    )

@app.route("/scan", methods=["GET"])
def driver_scan_page():
    return render_cached_template("scan_page", SCAN_HTML, csrf_token=csrf_token_value())

@app.route("/my-parking", methods=["GET"])
def my_parking_page():
    return render_cached_template("my_parking_page", MY_PARKING_HTML, csrf_token=csrf_token_value())

@app.route("/api/status", methods=["GET"])
def api_status():
    # Keep the public driver status endpoint small and read-only. Avoid loading,
    # enriching, and formatting the full recent-session table on every 3s poll.
    with lock:
        bays = list(state["bays"])
        data = {
            "bays": bays,
            "occupied": bays.count(1),
            "free_slots": bays.count(0),
            "hardware_synced": bool(state["hw_synced"]),
            "ai_risk": state["ai_risk"],
            "pred_occ_pct": state["pred_occ_pct"],
            "pred_bays": state["pred_bays"],
            "fullness_prob": state["fullness_prob"],
            "ai_note": state["ai_clamped_note"],
        }

    vehicle_by_bay = {}
    conn = get_conn()
    try:
        rows = conn.execute(
            """SELECT vehicle_id, bay_number
               FROM parking_sessions
               WHERE bay_number BETWEEN 1 AND 4
                 AND session_status IN (?, ?, ?)
               ORDER BY session_id DESC LIMIT 4""",
            OPEN_STATES,
        ).fetchall()
        for row in rows:
            bay = row["bay_number"]
            if bay in (1, 2, 3, 4) and str(bay) not in vehicle_by_bay:
                vehicle_by_bay[str(bay)] = row["vehicle_id"]
    except sqlite3.Error as exc:
        app.logger.exception("Driver /api/status database query failed")
        return jsonify({"error": "Parking status is temporarily unavailable."}), 503
    finally:
        conn.close()

    data["vehicles_by_bay"] = vehicle_by_bay
    response = jsonify(data)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

@app.route("/api/ai-forecast-history", methods=["GET"])
def api_ai_forecast_history():
    """Returns recent saved 30-minute AI snapshots for the public driver chart."""
    conn = get_conn()
    try:
        rows = conn.execute(
            """SELECT pred_id, predicted_at, horizon_min, occupied_bays, pred_bays,
                      pred_occ_pct, prob_full_pct, risk_label, hour_clamped,
                      actual_bays, actual_occ_pct, evaluated_at
               FROM ai_predictions
               ORDER BY pred_id DESC LIMIT 12"""
        ).fetchall()
    except sqlite3.Error:
        app.logger.exception("Driver AI forecast-history query failed")
        return jsonify({"error": "AI forecast history is temporarily unavailable."}), 503
    finally:
        conn.close()

    response = jsonify({"history": [dict(row) for row in reversed(rows)]})
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

@app.route("/api/session/<vehicle_id>", methods=["GET"])
def api_vehicle_session(vehicle_id):
    vehicle_id = vehicle_id.strip().upper()
    if vehicle_id not in {"CAR001", "CAR002", "CAR003", "CAR004"}:
        return jsonify({"error": "Invalid vehicle ID. Use CAR001-CAR004."}), 400
    conn = get_conn()
    try:
        row = conn.execute(
            """SELECT session_id, vehicle_id, bay_number, entry_time, billing_time, payment_time,
                      exit_time, duration_minutes, parking_fee, payment_status, session_status
               FROM parking_sessions WHERE vehicle_id=?
               ORDER BY session_id DESC LIMIT 1""", (vehicle_id,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return jsonify({"error": "No parking record found for this vehicle."}), 404
    result = dict(row)
    # Do not expose a live fee estimate that differs from the backend's checkout billing.
    response = jsonify(result)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

@app.route("/api/payment/<vehicle_id>", methods=["POST"])
def api_driver_payment(vehicle_id):
    """Confirm the simulated checkout payment from the Driver Portal."""
    vehicle_id = vehicle_id.strip().upper()
    valid_ids = {"CAR001", "CAR002", "CAR003", "CAR004"}
    if vehicle_id not in valid_ids:
        return jsonify({"error": "Invalid vehicle ID. Use CAR001-CAR004."}), 400

    payload = request.get_json(silent=True)
    payload = payload if isinstance(payload, dict) else {}
    sid = parse_optional_int(payload.get("session_id"))
    if sid is None:
        return jsonify({"error": "A valid session ID is required."}), 400

    conn = get_conn()
    try:
        row = conn.execute(
            """SELECT session_id, vehicle_id, payment_status, session_status
               FROM parking_sessions
               WHERE session_id=? AND vehicle_id=?""",
            (sid, vehicle_id),
        ).fetchone()
    except sqlite3.Error:
        app.logger.exception("Driver payment validation query failed")
        return jsonify({"error": "Payment status is temporarily unavailable. Please retry."}), 503
    finally:
        conn.close()

    if row is None:
        return jsonify({"error": "This session does not belong to the selected vehicle."}), 404
    if row["session_status"] != "PAYMENT_PENDING" or row["payment_status"] != "UNPAID":
        return jsonify({"error": "This session is not awaiting payment. Refresh the parking pass."}), 409

    # Do not allow a Driver Portal request to pay a different checkout transaction.
    with lock:
        pe = dict(state["pending_exit"]) if state["pending_exit"] else None
    if not pe or pe.get("session_id") != sid or pe.get("vehicle_id") != vehicle_id:
        return jsonify({"error": "This vehicle is not the active checkout. Refresh and try again."}), 409

    paid = complete_payment(source="Driver Portal", expected_session_id=sid)
    if not paid:
        return jsonify({"error": "Payment was not confirmed. The checkout may have changed; refresh the pass."}), 409

    response = jsonify({
        "success": True,
        "message": (
            f"Simulated payment confirmed for {vehicle_id}. Exit is authorized; "
            "the bay will be released only after exit clearance."
        ),
        "session_id": sid,
        "payment_status": "PAID",
        "session_status": "EXIT_AUTHORIZED",
    })
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = ""
    if request.method == "POST":
        password = request.form.get("password", "")
        if not ADMIN_PASSWORD:
            error = "Admin password is not configured. Set the ADMIN_PASSWORD environment variable first."
        elif hmac.compare_digest(password.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8")):
            session.clear()
            session.permanent = True
            session["is_admin"] = True
            csrf_token_value()
            return redirect(url_for("admin_dashboard"))
        else:
            error = "Incorrect password."
    return render_template_string("""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="theme-patch" content="stage5c-obsidian-gold-login">
  <title>Admin Login - Smart Parking</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root{
      --bg:#090b0f;--card:#131822;--border:rgba(255,255,255,.10);
      --gold:#f5b800;--gold-hi:#ffd23f;--gold-dim:rgba(245,184,0,.14);--gold-bd:rgba(245,184,0,.44);
      --text:#f4f7fb;--muted:#94a3b8;
      --fd:"Barlow Condensed","Barlow","Segoe UI",Arial,sans-serif;
      --fb:"Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
      --fm:"JetBrains Mono","Cascadia Mono",Consolas,monospace;
    }
    *{box-sizing:border-box;}
    @keyframes fadeUp{from{opacity:0;transform:translateY(14px);}to{opacity:1;transform:translateY(0);} }
    @keyframes scanY{0%{transform:translateY(-100%);opacity:0;}15%{opacity:.65;}85%{opacity:.65;}100%{transform:translateY(260px);opacity:0;} }
    @keyframes pulseDot{0%{transform:scale(.9);opacity:.9;}75%{transform:scale(2.1);opacity:0;}100%{transform:scale(2.1);opacity:0;} }
    @keyframes beamSweep{0%{transform:translateX(-160%) skewX(-22deg);}100%{transform:translateX(260%) skewX(-22deg);} }
    body{
      margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px;
      font-family:var(--fb);color:var(--text);background-color:var(--bg);
      background-image:
        radial-gradient(ellipse 75% 45% at 50% -10%,rgba(245,184,0,.16),transparent 65%),
        radial-gradient(ellipse 50% 40% at 92% 90%,rgba(59,130,246,.08),transparent 60%),
        linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),
        linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px);
      background-size:100% 100%,100% 100%,42px 42px,42px 42px;
    }
    .shell{
      width:100%;max-width:820px;display:grid;grid-template-columns:1.05fr 1fr;overflow:hidden;
      border-radius:20px;border:1px solid var(--border);
      background:linear-gradient(180deg,rgba(22,28,39,.96),rgba(13,17,24,.98));
      box-shadow:0 24px 64px rgba(0,0,0,.62),0 1px 0 rgba(255,255,255,.06) inset;
      animation:fadeUp .5s cubic-bezier(.22,1,.36,1) forwards;
    }
    .visual{
      position:relative;padding:28px 26px;display:flex;flex-direction:column;justify-content:space-between;
      background:radial-gradient(ellipse 85% 60% at 50% 35%,rgba(245,184,0,.12),transparent 70%),linear-gradient(160deg,#121824,#0a0e14);
      border-right:1px solid rgba(255,255,255,.08);overflow:hidden;
    }
    .visual::after{
      content:"";position:absolute;left:0;right:0;top:0;height:28px;pointer-events:none;
      background:linear-gradient(180deg,rgba(245,184,0,.11),transparent);
      animation:scanY 5.2s linear infinite;
    }
    .brand{display:flex;align-items:center;gap:12px;position:relative;z-index:2;}
    .logo-mark{
      width:42px;height:42px;border-radius:11px;flex:0 0 auto;
      background:linear-gradient(145deg,#ffd23f,#f5b800 55%,#d49b00);color:#0a0c10;
      font-family:var(--fd);font-weight:800;font-size:26px;line-height:1;
      display:flex;align-items:center;justify-content:center;
      box-shadow:0 0 0 1px rgba(255,255,255,.25) inset,0 6px 18px rgba(245,184,0,.28);
    }
    .brand-title{font-family:var(--fd);font-size:23px;font-weight:800;letter-spacing:1.1px;text-transform:uppercase;line-height:1.05;}
    .brand-sub{font-size:10.5px;font-weight:700;color:var(--gold);letter-spacing:1.2px;text-transform:uppercase;margin-top:2px;}
    .stage-bay{
      position:relative;z-index:2;margin:22px auto 18px;width:154px;height:178px;border-radius:14px;
      border:1px solid rgba(245,184,0,.35);background:linear-gradient(180deg,#121721,#0b0f16);
      display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;
      box-shadow:0 12px 28px rgba(0,0,0,.45),0 0 26px rgba(245,184,0,.09);
    }
    .stage-bay::before{
      content:"";position:absolute;inset:10px 10px 8px;border-left:2px dashed rgba(255,255,255,.18);
      border-right:2px dashed rgba(255,255,255,.18);border-top:2px solid rgba(245,184,0,.55);border-radius:6px 6px 0 0;pointer-events:none;
    }
    .stage-bay .car-svg{width:66px;height:108px;filter:drop-shadow(0 10px 14px rgba(0,0,0,.7));}
    .stage-tag{font-family:var(--fm);font-size:9.5px;color:var(--gold-hi);letter-spacing:.9px;text-transform:uppercase;}
    .specs{position:relative;z-index:2;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;}
    .spec{padding:8px 6px;border-radius:9px;text-align:center;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);font-family:var(--fm);font-size:9.5px;color:#cbd5e1;}
    .spec b{display:block;font-family:var(--fd);font-size:13px;letter-spacing:.6px;color:var(--gold-hi);margin-bottom:1px;}
    .hazard{position:relative;z-index:2;height:3px;border-radius:2px;margin-top:16px;opacity:.65;background:repeating-linear-gradient(-45deg,#f5b800,#f5b800 8px,#0a0c10 8px,#0a0c10 16px);}
    .box{padding:36px 32px;display:flex;flex-direction:column;justify-content:center;}
    .badge{
      display:inline-flex;align-items:center;gap:7px;align-self:flex-start;
      background:var(--gold-dim);color:var(--gold-hi);border:1px solid var(--gold-bd);
      font-family:var(--fm);font-size:10.5px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;
      padding:4px 11px;border-radius:999px;margin-bottom:14px;
    }
    .b-dot{position:relative;width:7px;height:7px;border-radius:50%;background:#22c55e;}
    .b-dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:#22c55e;animation:pulseDot 1.9s ease-out infinite;}
    h2{margin:0 0 8px;font-family:var(--fd);font-size:34px;font-weight:800;letter-spacing:.8px;text-transform:uppercase;line-height:1;color:#fff;}
    .sub{margin:0 0 22px;color:var(--muted);font-size:13.5px;line-height:1.5;}
    label.fl{display:block;font-size:11px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;color:var(--gold);margin-bottom:6px;}
    .pw-wrap{position:relative;margin-bottom:14px;}
    input[type="password"],input[type="text"]{
      width:100%;padding:12px 62px 12px 13px;border:1px solid rgba(255,255,255,.16);border-radius:10px;
      background:#080a0f;color:#fff;font-family:var(--fm);font-size:14px;transition:border-color .18s ease,box-shadow .18s ease;
    }
    input:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(245,184,0,.20);}
    .pw-toggle{
      position:absolute;right:8px;top:50%;transform:translateY(-50%);
      border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.06);color:#cbd5e1;
      border-radius:7px;padding:4px 8px;font-family:var(--fm);font-size:10px;font-weight:700;cursor:pointer;
    }
    .pw-toggle:hover{border-color:var(--gold-bd);color:var(--gold-hi);}
    button.submit-btn{
      position:relative;overflow:hidden;width:100%;padding:12px;border:0;border-radius:10px;
      background:linear-gradient(135deg,#ffd23f,#f5b800 58%,#de9f00);color:#0a0c10;
      font-family:var(--fb);font-size:15px;font-weight:700;letter-spacing:.35px;cursor:pointer;
      box-shadow:0 6px 18px rgba(245,184,0,.26),0 1px 0 rgba(255,255,255,.4) inset;
      transition:transform .15s ease,box-shadow .2s ease,filter .2s ease;
    }
    button.submit-btn::after{content:"";position:absolute;top:0;bottom:0;left:0;width:45%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.45),transparent);transform:translateX(-160%) skewX(-22deg);}
    button.submit-btn:hover{transform:translateY(-1px);box-shadow:0 10px 24px rgba(245,184,0,.35);filter:brightness(1.04);}
    button.submit-btn:hover::after{animation:beamSweep .7s ease;}
    .err{margin:14px 0 0;color:#fca5a5;font-size:13px;min-height:18px;border-radius:9px;}
    .err:not(:empty){padding:9px 12px;background:rgba(239,68,68,.14);border:1px solid rgba(239,68,68,.45);}
    .back{
      display:inline-flex;align-items:center;gap:6px;margin-top:18px;color:#cbd5e1;
      font-size:13.5px;font-weight:600;text-decoration:none;align-self:flex-start;transition:color .16s ease;
    }
    .back:hover{color:var(--gold-hi);}
    @media(max-width:720px){
      .shell{grid-template-columns:1fr;max-width:430px;}
      .visual{border-right:0;border-bottom:1px solid rgba(255,255,255,.08);padding:22px 22px 18px;}
      .stage-bay{display:none;}
      .box{padding:26px 22px;}
    }
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;} }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="visual">
      <div class="brand">
        <span class="logo-mark" aria-hidden="true">P</span>
        <div>
          <div class="brand-title">Smart Parking</div>
          <div class="brand-sub">Command Deck Access</div>
        </div>
      </div>
      <div class="stage-bay" aria-hidden="true">
        {{ lambo_svg|safe }}
        <span class="stage-tag">Telemetry Link Ready</span>
      </div>
      <div>
        <div class="specs">
          <div class="spec"><b>4 BAYS</b>Live Deck</div>
          <div class="spec"><b>IR1 / IR2</b>Gate Sync</div>
          <div class="spec"><b>30 MIN</b>AI Horizon</div>
        </div>
        <div class="hazard" aria-hidden="true"></div>
      </div>
    </aside>
    <main class="box">
      <span class="badge"><span class="b-dot" aria-hidden="true"></span>Smart Parking</span>
      <h2>Admin Login</h2>
      <p class="sub">Sign in to manage bays, sensors, sessions, and AI forecasts.</p>
      <form method="post">
        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
        <label class="fl" for="admin-pw">Administrator Password</label>
        <div class="pw-wrap">
          <input id="admin-pw" type="password" name="password" placeholder="Admin password" required autofocus>
          <button id="pw-toggle" type="button" class="pw-toggle">SHOW</button>
        </div>
        <button class="submit-btn" type="submit">Log in</button>
      </form>
      <p class="err">{{ error }}</p>
      <a class="back" href="/">&larr; Back to driver page</a>
    </main>
  </div>
  <script>
    (function(){
      const b = document.getElementById("pw-toggle"), p = document.getElementById("admin-pw");
      if (b && p) b.addEventListener("click", () => {
        const show = p.type === "password";
        p.type = show ? "text" : "password";
        b.textContent = show ? "HIDE" : "SHOW";
      });
    })();
  </script>
</body>
</html>
    """, error=error, csrf_token=csrf_token_value(), lambo_svg=LAMBO_SVG_HTML)

@app.route("/admin/logout", methods=["POST"])
@admin_required
def admin_logout():
    session.clear()
    return redirect(url_for("index"))


def build_admin_state_snapshot():
    with lock:
        bays = list(state["bays"])
        pe_copy = dict(state["pending_entry"]) if state["pending_entry"] else None
        elapsed = int(max(0.0, time.monotonic() - pe_copy["created_ts"])) if pe_copy else 0
        return {
            "bays": bays,
            "free_slots": bays.count(0),
            "hw_synced": state["hw_synced"],
            "hw_free_mismatch": state["hw_free_mismatch"],
            "hw_free_reported": state["hw_free_reported"],
            "gate_in": state["gate_in"],
            "gate_out": state["gate_out"],
            "ir1": state["ir1"],
            "ir2": state["ir2"],
            "entry_scan_requested": state["entry_scan_requested"],
            "exit_scan_requested": state["exit_scan_requested"],
            "ai_risk": state["ai_risk"],
            "pred_occ_pct": state["pred_occ_pct"],
            "pred_bays": state["pred_bays"],
            "fullness_prob": state["fullness_prob"],
            "ai_clamped_note": state["ai_clamped_note"],
            "ai_debug": state["ai_debug"],
            "sim_hour": state["sim_hour"],
            "pending_entry": pe_copy,
            "pending_entry_elapsed_sec": elapsed,
            "pending_entry_timed_out": bool(pe_copy and elapsed >= PENDING_ENTRY_TIMEOUT_SEC),
            "pending_exit": dict(state["pending_exit"]) if state["pending_exit"] else None,
            "exit_authorized": dict(state["exit_authorized"]) if state["exit_authorized"] else None,
            "last_event": state["last_event"],
        }


def build_admin_payload():
    return {
        "state": build_admin_state_snapshot(),
        "rows": get_sessions(),
        "ai_rows": [dict(r) for r in get_recent_ai_predictions(8)],
        "demo": DEMO_TIME_SCALE,
        "use_serial": USE_SERIAL,
        "server_now_ms": int(time.time() * 1000),
    }


@app.route("/api/admin/status", methods=["GET"])
@admin_required
def api_admin_status():
    response = jsonify(build_admin_payload())
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.route("/admin")
@admin_required
def admin_dashboard():
    return render_cached_template(
        "admin_dashboard", HTML,
        state=build_admin_state_snapshot(),
        rows=get_sessions(),
        ai_rows=get_recent_ai_predictions(8),
        demo=DEMO_TIME_SCALE,
        use_serial=USE_SERIAL,
        server_now_ms=int(time.time() * 1000),
        csrf_token=csrf_token_value(),
        lambo_svg=LAMBO_SVG_HTML,
    )

@app.route("/scan/<gate>", methods=["POST"])
def scan_vehicle(gate):
    gate = gate.strip().lower()
    if gate not in ("entry", "exit"):
        return ("Invalid gate. Use /scan/entry or /scan/exit.", 404)

    json_data = request.get_json(silent=True)
    data = json_data if isinstance(json_data, dict) else request.form
    vehicle_id = str(data.get("vehicle_id") or "").strip().upper()
    valid_ids = {"CAR001", "CAR002", "CAR003", "CAR004"}
    if vehicle_id not in valid_ids:
        return ("Invalid vehicle QR code. Expected CAR001-CAR004.", 400)

    if USE_SERIAL:
        with lock:
            scan_ready = (
                state["entry_scan_requested"] if gate == "entry"
                else state["exit_scan_requested"]
            )
        if not scan_ready:
            return ("No vehicle is currently detected at this gate.", 409)

    if gate == "entry":
        if not handle_hardware_entry_scan(vehicle_id):
            return ("Entry authorization failed; check the dashboard event.", 409)
        return (f"{vehicle_id} entry authorized. Waiting for bay assignment.", 200)

    if not prepare_exit(vehicle_id):
        return ("Exit checkout failed; check the dashboard event.", 409)
    return (f"{vehicle_id} checkout prepared. Waiting for payment.", 200)

def admin_action_response():
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        response = jsonify(build_admin_payload())
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response, 200
    return redirect(url_for("admin_dashboard"))


@app.route("/sim_entry", methods=["POST"])
@admin_required
def sim_entry():
    if USE_SERIAL:
        return ("Simulation entry disabled in hardware mode.", 403)
    vehicle_id = request.form.get("vehicle_id", "").strip().upper()
    bay_num = parse_optional_int(request.form.get("bay"))
    if bay_num not in (1, 2, 3, 4):
        with lock:
            state["last_event"] = "Simulation entry rejected: choose Bay 1 to Bay 4."
        return ("Invalid bay number. Choose 1, 2, 3, or 4.", 400)
    record_entry(vehicle_id, bay_num)
    return admin_action_response()

@app.route("/sim_exit", methods=["POST"])
@admin_required
def sim_exit():
    if USE_SERIAL:
        return ("Simulation exit disabled in hardware mode.", 403)
    vehicle_id = request.form.get("vehicle_id", "").strip().upper()
    prepare_exit(vehicle_id)
    return admin_action_response()

@app.route("/confirm_pay", methods=["POST"])
@admin_required
def confirm_pay():
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    complete_payment(source="Flask Admin", expected_session_id=sid)
    return admin_action_response()

@app.route("/sim_exit_clear", methods=["POST"])
@admin_required
def sim_exit_clear():
    if USE_SERIAL:
        return ("Simulation exit is disabled in hardware mode.", 403)
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    finalize_exit(source="Simulation Exit Cleared", expected_session_id=sid, force_manual=True)
    return admin_action_response()

@app.route("/manual_complete_exit", methods=["POST"])
@admin_required
def manual_complete_exit():
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    if request.form.get("confirm_override") != "1":
        with lock:
            state["last_event"] = "Manual exit override requires ticking the confirmation box."
        return admin_action_response()
    finalize_exit(
        source="Manual Reconciliation Override",
        expected_session_id=sid,
        force_manual=True,
    )
    return admin_action_response()

@app.route("/assign_pending_bay", methods=["POST"])
@admin_required
def assign_pending_bay():
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    bay_num = parse_optional_int(request.form.get("bay"))
    if bay_num not in (1, 2, 3, 4):
        return ("Invalid bay number.", 400)
    with lock:
        pe = dict(state["pending_entry"]) if state["pending_entry"] else None
    if pe and pe["session_id"] == sid:
        assign_bay_to_pending_entry(sid, pe["vehicle_id"], bay_num, source="Flask Manual")
    return admin_action_response()

@app.route("/cancel_pending_entry", methods=["POST"])
@admin_required
def cancel_pending_entry_route():
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    cancel_pending_entry(source="Flask Manual Cancel", expected_session_id=sid)
    return admin_action_response()

@app.route("/resend_exit_cmd", methods=["POST"])
@admin_required
def resend_exit_cmd_route():
    sid = parse_optional_int(request.form.get("session_id"))
    if sid is None:
        return ("Invalid session ID.", 400)
    resend_exit_command(expected_session_id=sid)
    return admin_action_response()

@app.route("/set_hour", methods=["POST"])
@admin_required
def set_hour():
    val = request.form.get("sim_hour", "live").strip().lower()
    if val == "live":
        new_hour = None
    else:
        try:
            parsed = float(val)
        except ValueError:
            with lock:
                state["last_event"] = f"Invalid hour '{val}' ignored (must be 'live' or 0-23.9)."
            return admin_action_response()
        if not (0.0 <= parsed < 24.0):
            with lock:
                state["last_event"] = f"Hour {parsed} out of range (must be 0-23.9)."
            return admin_action_response()
        new_hour = parsed
    with lock:
        state["sim_hour"] = new_hour
        if new_hour is None:
            state["last_event"] = "AI test clock set to Real Clock."
        else:
            hh = int(new_hour)
            mm = int(round((new_hour - hh) * 60))
            state["last_event"] = f"AI test clock set to {hh:02d}:{mm:02d}."
    sync_all_to_blynk(wait=True, wait_timeout=2.0)
    return admin_action_response()

_runtime_lock = threading.Lock()
_runtime_started = False


def start_runtime():
    """Initialize required runtime state, then start non-blocking background services."""
    global ser, _runtime_started, _blynk_worker_started, _ai_loader_started, _sync_worker_started
    with _runtime_lock:
        if _runtime_started:
            return False

        startup_started = time.perf_counter()
        print("[STARTUP] Initializing parking database...")
        step_started = time.perf_counter()
        init_db()
        print(f"[STARTUP] Database ready in {time.perf_counter() - step_started:.2f}s")

        step_started = time.perf_counter()
        restore_runtime_state()
        print(f"[STARTUP] Runtime state restored in {time.perf_counter() - step_started:.2f}s")

        if USE_SERIAL:
            import serial
            step_started = time.perf_counter()
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            # Let the controller reset after opening its serial port.
            time.sleep(1.0)
            threading.Thread(target=serial_read_loop, daemon=True, name="serial-reader").start()
            print(f"[STARTUP] Serial connected in {time.perf_counter() - step_started:.2f}s")

        if ENABLE_DIRECT_BLYNK and BLYNK_TOKEN:
            if not _blynk_worker_started:
                threading.Thread(target=_blynk_worker, daemon=True, name="blynk-writer").start()
                _blynk_worker_started = True
            threading.Thread(target=blynk_poll_loop, daemon=True, name="blynk-poller").start()
        elif ENABLE_DIRECT_BLYNK:
            print("[BLYNK] No BLYNK_TOKEN configured; cloud sync is skipped.")

        if not _sync_worker_started:
            _sync_worker_started = True
            threading.Thread(target=_ai_sync_worker, daemon=True, name="ai-sync-worker").start()

        if not _ai_loader_started:
            threading.Thread(target=load_ai_model, daemon=True, name="ai-model-loader").start()
            _ai_loader_started = True
        threading.Thread(target=ai_forecast_loop, daemon=True, name="ai-forecast-loop").start()

        # Queue a non-blocking initial state/Blynk snapshot; model loading remains asynchronous.
        sync_all_to_blynk(log_pred=False)
        # Do not run model prediction or external HTTP calls on the Waitress startup path.
        _runtime_started = True
        print(f"[STARTUP] Ready to serve requests in {time.perf_counter() - startup_started:.2f}s")
        return True


if __name__ == "__main__":
    start_runtime()
    port = int(os.getenv("PORT", "5000"))
    use_https = os.getenv("USE_HTTPS", "0") == "1"
    use_waitress = os.getenv("USE_WAITRESS", "1") == "1"
    threads = max(4, int(os.getenv("WAITRESS_THREADS", "8")))
    host = os.getenv("HOST", "0.0.0.0" if use_https else FLASK_HOST)

    if use_https:
        cert_file = os.path.join(BASE_DIR, "cert.pem")
        key_file = os.path.join(BASE_DIR, "key.pem")
        ssl_ctx = (cert_file, key_file) if os.path.exists(cert_file) and os.path.exists(key_file) else "adhoc"
        print("[SERVER] Waitress does not terminate TLS; using Flask HTTPS. For tunnel HTTPS, set USE_HTTPS=0 and TRUST_PROXY=1.")
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True, ssl_context=ssl_ctx)
    elif use_waitress:
        try:
            from waitress import serve
        except ImportError:
            print("[SERVER WARN] waitress is not installed; falling back to Flask threaded server.")
            app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
        else:
            print(f"[SERVER] Serving with Waitress on http://{host}:{port} (threads={threads})")
            serve(app, host=host, port=port, threads=threads, connection_limit=100,
                  channel_timeout=30, expose_tracebacks=False)
    else:
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)



