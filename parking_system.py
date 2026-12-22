import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta

import joblib
import numpy as np
import requests
from flask import Flask, redirect, render_template_string, request, url_for

# ==================== CONFIGURATION ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "parking.db")
MODEL_FILE = os.path.join(BASE_DIR, "parking_model.pkl")

# Set False once ESP32 publishes directly to Blynk (never run two clients on one token)
ENABLE_DIRECT_BLYNK = True
BLYNK_SERVER = "sgp1.blynk.cloud"       # Check Blynk.Console region if HTTP 308 appears
BLYNK_TOKEN = "ICdIFtKR4Fx7EKmcmz7-1MKxEyuWIQdA"   # Paste your newly regenerated token locally only

USE_SERIAL = False          # Keep False for software simulation; True when ESP32 is connected
SERIAL_PORT = "COM4"        # Verify in Windows Device Manager -> Ports (COM & LPT)
BAUD_RATE = 115200

DEMO_TIME_SCALE = True      # True: 10 real seconds = 60 demo minutes (1 billed hour)
RATE_PER_HOUR = 2.00

OPEN_STATES = ("ACTIVE", "PAYMENT_PENDING", "EXIT_AUTHORIZED")

# ==================== LOAD TRAINED AI MODEL ====================
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"Missing {MODEL_FILE}. Run 'python train_ai.py' first in {BASE_DIR}."
    )
ai_model = joblib.load(MODEL_FILE)["model"]

# ==================== SHARED STATE ====================
app = Flask(__name__)
lock = threading.Lock()
ser = None

state = {
    "bays": [0, 0, 0, 0],         # 0 = Empty, 1 = Occupied
    "hw_free": None,              # FREE count reported by DE1-SoC in P: packets
    "gate_in": 0,                 # 0 = Closed, 1 = Open
    "gate_out": 0,                # 0 = Closed, 1 = Open
    "ir1": 0,                     # Current entrance IR reading
    "ir2": 0,                     # Current exit IR reading
    "prev_ir1": None,             # Used for rising/falling edge detection
    "prev_ir2": None,
    "entry_scan_requested": False,
    "exit_scan_requested": False,
    "ai_risk": "LOW RISK",
    "sim_hour": None,             # None = real laptop clock
    "ai_debug": "Waiting for prediction...",
    "pending_entry": None,        # {"session_id", "vehicle_id", "baseline_bays", "ambiguous"}
    "pending_exit": None,         # PAYMENT_PENDING: {"session_id", "vehicle_id", "bay", "duration_str", "fee"}
    "exit_authorized": None,      # EXIT_AUTHORIZED: {"session_id", "vehicle_id", "bay", "ir2_cleared"}
    "last_event": "System started (v2 four-state flow).",
}

# ==================== SQLITE DATABASE ====================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS parking_sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id TEXT NOT NULL,
            bay_number INTEGER,
            entry_time TEXT NOT NULL,
            billing_time TEXT,
            exit_time TEXT,
            duration_minutes REAL,
            parking_fee REAL,
            payment_status TEXT NOT NULL,
            session_status TEXT NOT NULL
        )
    """)

    # Safe migration for existing parking.db created with v1 schema
    cols = {row[1] for row in conn.execute("PRAGMA table_info(parking_sessions)").fetchall()}
    if "billing_time" not in cols:
        conn.execute("ALTER TABLE parking_sessions ADD COLUMN billing_time TEXT")
        conn.execute(
            """UPDATE parking_sessions
               SET billing_time = exit_time
               WHERE billing_time IS NULL AND exit_time IS NOT NULL"""
        )
        print("[DB] Migrated parking_sessions: added billing_time column.")

    # Normalize legacy mixed-case status values from v1
    conn.execute("UPDATE parking_sessions SET session_status='ACTIVE' WHERE session_status='Active'")
    conn.execute("UPDATE parking_sessions SET session_status='COMPLETED' WHERE session_status='Completed'")
    conn.commit()
    conn.close()

def get_sessions():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM parking_sessions ORDER BY session_id DESC LIMIT 20"
    ).fetchall()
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

# ==================== AI PREDICTION (DECISION TREE) ====================
def get_live_rates_from_db():
    # Use a 3-min rolling window in demo mode so rapid test entries register immediately
    window_min = 3.0 if DEMO_TIME_SCALE else 10.0
    cutoff = (datetime.now() - timedelta(minutes=window_min)).strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(DB_FILE)
    arrivals = conn.execute(
        "SELECT COUNT(*) FROM parking_sessions WHERE entry_time >= ?",
        (cutoff,),
    ).fetchone()[0]
    # Only count vehicles that have physically exited (COMPLETED) as departures
    departures = conn.execute(
        """SELECT COUNT(*) FROM parking_sessions
           WHERE session_status='COMPLETED' AND exit_time IS NOT NULL AND exit_time >= ?""",
        (cutoff,),
    ).fetchone()[0]
    conn.close()
    return round(arrivals / window_min, 3), round(departures / window_min, 3)

def predict_ai_risk(occupied: int, sim_hour):
    available = 4 - occupied
    arr_rate, dep_rate = get_live_rates_from_db()
    now = datetime.now()
    hour = now.hour if sim_hour is None else int(sim_hour)
    day = now.weekday()  # 0=Mon .. 6=Sun

    features = np.array([[occupied, available, arr_rate, dep_rate, hour, day]])
    pred = str(ai_model.predict(features)[0])
    probs = ai_model.predict_proba(features)[0]
    conf = round(float(probs[list(ai_model.classes_).index(pred)]) * 100, 1)

    debug_text = (
        f"occ={occupied}, free={available}, arr={arr_rate}/min, "
        f"dep={dep_rate}/min, hour={hour}, day={day} -> {pred} ({conf}%)"
    )
    return pred, debug_text

# ==================== BLYNK HTTPS SYNC ====================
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

def blynk_get_pay_button() -> int:
    if not ENABLE_DIRECT_BLYNK or not BLYNK_TOKEN or BLYNK_TOKEN == "YOUR_BLYNK_AUTH_TOKEN":
        return 0
    url = f"https://{BLYNK_SERVER}/external/api/get"
    try:
        r = requests.get(url, params={"token": BLYNK_TOKEN, "V11": ""}, timeout=3)
        if r.status_code == 200:
            val = r.text.strip().strip('[]"')
            return 1 if val == "1" else 0
    except Exception as e:
        print(f"[BLYNK] Poll warning: {e}")
    return 0

def sync_all_to_blynk(extra_updates=None):
    with lock:
        bays = list(state["bays"])
        sim_hour = state["sim_hour"]
        hw_free = state["hw_free"]

    occupied = bays.count(1)
    free_slots = hw_free if (USE_SERIAL and hw_free is not None) else (4 - occupied)
    risk, debug_text = predict_ai_risk(occupied, sim_hour)

    with lock:
        state["ai_risk"] = risk
        state["ai_debug"] = debug_text
        pe = dict(state["pending_exit"]) if state["pending_exit"] else None
        payload = {
            "V0": free_slots,
            "V1": bays[0], "V2": bays[1], "V3": bays[2], "V4": bays[3],
            "V5": state["gate_in"],
            "V6": state["gate_out"],
            "V7": risk,
            "V8": pe["vehicle_id"] if pe else "No vehicle",
            "V9": pe["duration_str"] if pe else "00:00",
            "V10": f"RM {pe['fee']:.2f}" if pe else "RM 0.00",
        }
        if extra_updates:
            payload.update(extra_updates)

    if ENABLE_DIRECT_BLYNK:
        threading.Thread(target=blynk_batch_update, args=(payload,), daemon=True).start()

# ==================== SERIAL TO ESP32 ====================
def send_to_esp32(line: str):
    if ser and ser.is_open:
        try:
            ser.write((line.strip() + "\n").encode("utf-8"))
            print(f"[ESP32 TX] {line.strip()}")
        except Exception as e:
            print(f"[SERIAL] Write failed: {e}")
    else:
        print(f"[SIM ESP32 TX] {line.strip()}")

# Optional hooks for future qr_scanner.py integration
def on_ir1_vehicle_detected():
    print("[HOOK] IR1 rising edge -> ready for entrance QR scan.")

def on_ir2_vehicle_detected():
    print("[HOOK] IR2 rising edge -> ready for exit QR scan.")

# ==================== PARKING LOGIC (4-STATE FLOW) ====================
def has_open_session(conn, vehicle_id: str) -> bool:
    row = conn.execute(
        f"SELECT session_id FROM parking_sessions WHERE vehicle_id=? AND session_status IN {OPEN_STATES}",
        (vehicle_id,),
    ).fetchone()
    return row is not None

def record_entry(vehicle_id: str, bay_num: int):
    """Simulation helper: assigns bay directly and records ACTIVE session."""
    if not vehicle_id or bay_num not in (1, 2, 3, 4):
        with lock:
            state["last_event"] = "Please enter a valid vehicle ID and bay (1-4)."
        return

    with lock:
        if state["bays"][bay_num - 1] == 1:
            state["last_event"] = f"Bay {bay_num} is already occupied."
            return

    conn = sqlite3.connect(DB_FILE)
    if has_open_session(conn, vehicle_id):
        conn.close()
        with lock:
            state["last_event"] = f"{vehicle_id} already has an open session."
        return

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        """INSERT INTO parking_sessions
           (vehicle_id, bay_number, entry_time, payment_status, session_status)
           VALUES (?, ?, ?, 'UNPAID', 'ACTIVE')""",
        (vehicle_id, bay_num, now_str),
    )
    conn.commit()
    conn.close()

    with lock:
        if state["bays"][bay_num - 1] == 1:
            state["last_event"] = f"Bay {bay_num} became occupied during update."
            return
        state["bays"][bay_num - 1] = 1
        if not USE_SERIAL:
            state["gate_in"] = 1
        state["last_event"] = f"{vehicle_id} entered -> Bay {bay_num} (ACTIVE)."

    send_to_esp32(f"C:IN_OK,{vehicle_id}")
    sync_all_to_blynk()

    if not USE_SERIAL:
        def close_entry_gate():
            time.sleep(3)
            with lock:
                state["gate_in"] = 0
            sync_all_to_blynk()
        threading.Thread(target=close_entry_gate, daemon=True).start()

def handle_hardware_entry_scan(vehicle_id: str):
    """Hardware entry flow (for qr_scanner.py): holds bay=NULL until 1 bay turns 0->1."""
    if not vehicle_id:
        return

    with lock:
        if state["pending_entry"] is not None:
            state["last_event"] = (
                f"Hold {vehicle_id}: still waiting for {state['pending_entry']['vehicle_id']} to park."
            )
            return
        bays_snap = list(state["bays"])
        free_slots = state["hw_free"] if (USE_SERIAL and state["hw_free"] is not None) else bays_snap.count(0)
        if free_slots <= 0:
            state["last_event"] = f"Parking FULL. Entrance denied for {vehicle_id}."
            return

    conn = sqlite3.connect(DB_FILE)
    if has_open_session(conn, vehicle_id):
        conn.close()
        with lock:
            state["last_event"] = f"{vehicle_id} already has an open session."
        return

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute(
        """INSERT INTO parking_sessions
           (vehicle_id, bay_number, entry_time, payment_status, session_status)
           VALUES (?, NULL, ?, 'UNPAID', 'ACTIVE')""",
        (vehicle_id, now_str),
    )
    sid = cur.lastrowid
    conn.commit()
    conn.close()

    with lock:
        state["pending_entry"] = {
            "session_id": sid,
            "vehicle_id": vehicle_id,
            "baseline_bays": bays_snap,
            "ambiguous": False,
        }
        state["last_event"] = (
            f"{vehicle_id} authorized at entrance. Waiting for exactly 1 bay to become occupied."
        )

    send_to_esp32(f"C:IN_OK,{vehicle_id}")
    sync_all_to_blynk()

def assign_bay_to_pending_entry(session_id: int, vehicle_id: str, bay_num: int):
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        "UPDATE parking_sessions SET bay_number=? WHERE session_id=?",
        (bay_num, session_id),
    )
    conn.commit()
    conn.close()
    with lock:
        state["last_event"] = f"{vehicle_id} detected in Bay {bay_num} (ACTIVE)."
    sync_all_to_blynk()

def prepare_exit(vehicle_id: str):
    """State 1 -> 2: ACTIVE -> PAYMENT_PENDING (records billing_time, NOT exit_time)."""
    if not vehicle_id:
        with lock:
            state["last_event"] = "Please enter a valid vehicle ID."
        return

    with lock:
        if state["pending_exit"] is not None:
            state["last_event"] = (
                f"Exit checkout busy with {state['pending_exit']['vehicle_id']} (PAYMENT_PENDING)."
            )
            return
        if state["exit_authorized"] is not None:
            state["last_event"] = (
                f"Exit barrier busy with {state['exit_authorized']['vehicle_id']} (EXIT_AUTHORIZED)."
            )
            return

    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM parking_sessions WHERE vehicle_id=? AND session_status='ACTIVE'",
        (vehicle_id,),
    ).fetchone()
    if not row:
        conn.close()
        with lock:
            state["last_event"] = f"No ACTIVE session found for {vehicle_id}."
        return

    entry_dt = datetime.strptime(row["entry_time"], "%Y-%m-%d %H:%M:%S")
    billing_dt = datetime.now()
    elapsed_sec = max(1.0, (billing_dt - entry_dt).total_seconds())

    if DEMO_TIME_SCALE:
        duration_mins = (elapsed_sec / 10.0) * 60.0
    else:
        duration_mins = elapsed_sec / 60.0

    started_hours = max(1, math.ceil(duration_mins / 60.0))
    fee = started_hours * RATE_PER_HOUR
    hrs = int(duration_mins // 60)
    mins = int(duration_mins % 60)
    duration_str = f"{hrs:02d}:{mins:02d}"
    billing_str = billing_dt.strftime("%Y-%m-%d %H:%M:%S")

    conn.execute(
        """UPDATE parking_sessions
           SET billing_time=?, duration_minutes=?, parking_fee=?,
               payment_status='UNPAID', session_status='PAYMENT_PENDING'
           WHERE session_id=?""",
        (billing_str, round(duration_mins, 1), fee, row["session_id"]),
    )
    conn.commit()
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
            f"{vehicle_id} -> PAYMENT_PENDING. Fee: RM {fee:.2f}. Tap PAY NOW in Blynk!"
        )

    send_to_esp32(f"LCD:{vehicle_id},{duration_str},RM{fee:.2f}")
    sync_all_to_blynk()

def complete_payment(source="Flask Admin"):
    """State 2 -> 3: PAYMENT_PENDING -> EXIT_AUTHORIZED (does NOT mark COMPLETED yet)."""
    with lock:
        pe = state["pending_exit"]
        if not pe:
            return
        sid, vid, bay = pe["session_id"], pe["vehicle_id"], pe["bay"]
        state["pending_exit"] = None
        state["exit_authorized"] = {
            "session_id": sid,
            "vehicle_id": vid,
            "bay": bay,
            "ir2_cleared": False,
        }
        if not USE_SERIAL:
            state["gate_out"] = 1
        state["last_event"] = (
            f"{vid} PAID via {source} -> EXIT_AUTHORIZED. Waiting for vehicle to clear exit."
        )

    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """UPDATE parking_sessions
           SET payment_status='PAID', session_status='EXIT_AUTHORIZED'
           WHERE session_id=?""",
        (sid,),
    )
    conn.commit()
    conn.close()

    # Keep LCD display command (PAY:OK) separate from gate command (C:OUT_OK)
    send_to_esp32("PAY:OK")
    send_to_esp32(f"C:OUT_OK,{vid}")
    sync_all_to_blynk(extra_updates={"V11": 0})

def finalize_exit(source="Simulation Exit Cleared"):
    """State 3 -> 4: EXIT_AUTHORIZED -> COMPLETED (sets exit_time after physical clearance)."""
    with lock:
        ea = state["exit_authorized"]
        if not ea:
            return
        sid, vid, bay = ea["session_id"], ea["vehicle_id"], ea["bay"]
        state["exit_authorized"] = None
        if not USE_SERIAL:
            state["gate_out"] = 0
            if bay in (1, 2, 3, 4):
                state["bays"][bay - 1] = 0
        state["last_event"] = f"{vid} exited ({source}) -> COMPLETED."

    exit_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """UPDATE parking_sessions
           SET exit_time=?, session_status='COMPLETED'
           WHERE session_id=?""",
        (exit_str, sid),
    )
    conn.commit()
    conn.close()

    sync_all_to_blynk()

# ==================== FULL SERIAL PACKET PARSER ====================
def parse_serial_line(raw: str):
    """
    Processes full ESP32/DE1-SoC packets:
      P:IR1,IR2,B1,B2,B3,B4,FREE,GIN,GOUT   (from DE1-SoC via ESP32)
      S:IR1,IR2,B1,B2,B3,B4                 (direct STM32 format)
      ACK:... / ERR:...                     (acknowledgements / error messages)
      PAY:BTN                               (future hook when ESP32 handles Blynk V11)
    """
    line = raw.strip()
    if not line:
        return

    if line == "PAY:BTN":
        complete_payment(source="Blynk (via ESP32)")
        return

    if line.startswith("ACK:") or line.startswith("ERR:"):
        print(f"[HW MSG] {line}")
        with lock:
            state["last_event"] = f"Controller message: {line}"
        return

    is_p = line.startswith("P:")
    is_s = line.startswith("S:")
    if not (is_p or is_s):
        print(f"[SERIAL RX] {line}")
        return

    parts = [p.strip() for p in line[2:].split(",")]
    try:
        if is_p:
            if len(parts) < 9:
                print(f"[SERIAL] Short P: packet ignored: {line}")
                return
            ir1, ir2 = int(parts[0]), int(parts[1])
            new_bays = [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])]
            free_count = int(parts[6])
            gin, gout = int(parts[7]), int(parts[8])
            if not all(v in (0, 1) for v in (ir1, ir2, *new_bays, gin, gout)) or not (0 <= free_count <= 4):
                print(f"[SERIAL] Invalid values in P: packet: {line}")
                return
            if free_count != new_bays.count(0):
                print(f"[WARN] FREE={free_count} disagrees with bays={new_bays}")
        else:
            if len(parts) < 6:
                print(f"[SERIAL] Short S: packet ignored: {line}")
                return
            ir1, ir2 = int(parts[0]), int(parts[1])
            new_bays = [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])]
            free_count = None
            gin = gout = None
            if not all(v in (0, 1) for v in (ir1, ir2, *new_bays)):
                print(f"[SERIAL] Invalid values in S: packet: {line}")
                return
    except ValueError:
        print(f"[SERIAL] Non-integer packet ignored: {line}")
        return

    trigger_ir1 = False
    trigger_ir2 = False
    pending_assign = None
    should_finalize_exit = False
    need_sync = False

    with lock:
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
            if free_count != state["hw_free"]:
                state["hw_free"] = free_count
                need_sync = True
            if gin != state["gate_in"] or gout != state["gate_out"]:
                state["gate_in"] = gin
                state["gate_out"] = gout
                need_sync = True

        # Associate newly occupied bay with hardware pending_entry (Section 6)
        pe = state["pending_entry"]
        if pe is not None:
            newly_occ = [
                i + 1 for i in range(4)
                if pe["baseline_bays"][i] == 0 and new_bays[i] == 1
            ]
            if len(newly_occ) == 1:
                pending_assign = (pe["session_id"], pe["vehicle_id"], newly_occ[0])
                state["pending_entry"] = None
            elif len(newly_occ) > 1 and not pe["ambiguous"]:
                pe["ambiguous"] = True
                state["last_event"] = (
                    f"WARNING: Multiple bays changed ({newly_occ}) for {pe['vehicle_id']}. Check manually."
                )

        # Complete exit only after IR2 clears AND assigned bay is empty
        ea = state["exit_authorized"]
        if ea is not None:
            if ir2_falling:
                ea["ir2_cleared"] = True
            bay_num = ea["bay"]
            bay_is_empty = (bay_num not in (1, 2, 3, 4)) or (new_bays[bay_num - 1] == 0)
            if ea["ir2_cleared"] and bay_is_empty:
                should_finalize_exit = True

    if trigger_ir1:
        on_ir1_vehicle_detected()
    if trigger_ir2:
        on_ir2_vehicle_detected()
    if pending_assign is not None:
        assign_bay_to_pending_entry(*pending_assign)
    if should_finalize_exit:
        finalize_exit(source="Hardware Exit Sensor")
    elif need_sync:
        sync_all_to_blynk()

# ==================== BACKGROUND THREADS ====================
def blynk_poll_loop():
    """Polls V11 ONLY while a vehicle is in PAYMENT_PENDING (saves message quota)."""
    while True:
        if ENABLE_DIRECT_BLYNK:
            with lock:
                waiting = state["pending_exit"] is not None
            if waiting and blynk_get_pay_button() == 1:
                complete_payment(source="Blynk App")
        time.sleep(2.0)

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
HTML = """
<!doctype html>
<html>
<head>
  <title>Smart Parking Admin (v2)</title>
  <script>
    const SERVER_OFFSET_MS = {{ server_now_ms }} - Date.now();
    const MIN_PER_SEC = {{ 6.0 if demo else (1.0 / 60.0) }};

    function updateLiveTimers() {
      const nowMs = Date.now() + SERVER_OFFSET_MS;
      document.querySelectorAll(".live-dur").forEach(function (el) {
        const entryMs = Number(el.dataset.entryMs || 0);
        if (!entryMs) return;
        const elapsedSec = Math.max(0, (nowMs - entryMs) / 1000.0);
        const mins = elapsedSec * MIN_PER_SEC;
        const hh = String(Math.floor(mins / 60)).padStart(2, "0");
        const mm = String(Math.floor(mins % 60)).padStart(2, "0");
        el.textContent = mins.toFixed(1) + " (" + hh + ":" + mm + ") live";
      });
    }

    document.addEventListener("DOMContentLoaded", function () {
      updateLiveTimers();
      setInterval(updateLiveTimers, 1000);
    });

    setInterval(function () {
      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (tag !== "INPUT" && tag !== "SELECT") {
        location.reload();
      }
    }, 3000);
  </script>
  <style>
    body { font-family: Arial, sans-serif; max-width: 1080px; margin: 20px auto; padding: 0 16px; }
    .card { border: 1px solid #ccc; border-radius: 8px; padding: 14px; margin-bottom: 14px; }
    .bay { display: inline-block; width: 120px; padding: 10px; margin-right: 8px; text-align: center;
           border-radius: 6px; color: white; font-weight: bold; }
    .free { background: #2e7d32; } .occ { background: #c62828; }
    .ai-box { font-family: monospace; font-size: 13px; background: #f4f6f8;
              padding: 8px 10px; border-radius: 4px; border: 1px solid #ddd; }
    .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: bold; color: white; }
    .st-ACTIVE { background: #1565c0; }
    .st-PAYMENT_PENDING { background: #ef6c00; }
    .st-EXIT_AUTHORIZED { background: #6a1b9a; }
    .st-COMPLETED { background: #2e7d32; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: left; }
    button { padding: 6px 12px; cursor: pointer; }
  </style>
</head>
<body>
  <h2>Smart Parking Admin Panel — v2 (Flask + SQLite)</h2>
  <p><b>Status:</b> {{ state.last_event }} | <b>AI Risk:</b> {{ state.ai_risk }}
     | <b>Mode:</b> {{ "DEMO (10s = 1hr)" if demo else "REAL TIME" }}
     | <b>Serial:</b> {{ "LIVE" if use_serial else "SIM" }}</p>

  <div class="card">
    <h3>Live Bays ({{ state.free_slots }} / 4 Free)</h3>
    {% for b in state.bays %}
      <div class="bay {{ 'occ' if b else 'free' }}">
        Bay {{ loop.index }}<br>{{ 'OCCUPIED' if b else 'EMPTY' }}
      </div>
    {% endfor %}
    <p>
      Entry Gate: <b>{{ 'OPEN' if state.gate_in else 'CLOSED' }}</b> |
      Exit Gate: <b>{{ 'OPEN' if state.gate_out else 'CLOSED' }}</b> |
      IR1: <b>{{ 'DETECTED' if state.ir1 else 'CLEAR' }}</b> |
      IR2: <b>{{ 'DETECTED' if state.ir2 else 'CLEAR' }}</b>
      {% if state.entry_scan_requested %} | <b>[Scan Entry QR]</b>{% endif %}
      {% if state.exit_scan_requested %} | <b>[Scan Exit QR]</b>{% endif %}
    </p>

    <p class="ai-box"><b>AI Model Input &amp; Confidence:</b> {{ state.ai_debug }}</p>
    <form method="post" action="/set_hour">
      Clock for AI test:
      <select name="sim_hour">
        <option value="live" {{ 'selected' if state.sim_hour is none else '' }}>Real Clock</option>
        <option value="9" {{ 'selected' if state.sim_hour == 9 else '' }}>09:00 (Morning Peak)</option>
        <option value="14" {{ 'selected' if state.sim_hour == 14 else '' }}>14:00 (Off-Peak)</option>
        <option value="18" {{ 'selected' if state.sim_hour == 18 else '' }}>18:00 (Evening Peak)</option>
      </select>
      <button type="submit">Apply</button>
    </form>
  </div>

  {% if state.pending_entry %}
  <div class="card" style="background:#e8f5e9; border-color:#43a047;">
    <h3>Hardware Entry In Progress</h3>
    <p><b>{{ state.pending_entry.vehicle_id }}</b> authorized — waiting for 1 empty bay to turn occupied.</p>
  </div>
  {% endif %}

  <div class="card">
    <h3>Simulate Car Entry / Exit (Software Testing)</h3>
    <form method="post" action="/sim_entry" style="display:inline-block; margin-right:16px;">
      ID: <input name="vehicle_id" value="CAR001" size="8">
      Bay: <select name="bay"><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option></select>
      <button type="submit">Simulate Entry</button>
    </form>
    <form method="post" action="/sim_exit" style="display:inline-block;">
      ID: <input name="vehicle_id" value="CAR001" size="8">
      <button type="submit">Simulate Exit Scan</button>
    </form>
  </div>

  {% if state.pending_exit %}
  <div class="card" style="background:#fff8e1; border-color:#ffb300;">
    <h3>Vehicle Waiting for Payment (PAYMENT_PENDING)</h3>
    <p><b>{{ state.pending_exit.vehicle_id }}</b> | Billed Duration: <b>{{ state.pending_exit.duration_str }}</b>
       | Fee: <b>RM {{ '%.2f'|format(state.pending_exit.fee) }}</b></p>
    <form method="post" action="/confirm_pay">
      <button type="submit">Confirm Payment (Admin Backup)</button>
    </form>
  </div>
  {% endif %}

  {% if state.exit_authorized %}
  <div class="card" style="background:#f3e5f5; border-color:#8e24aa;">
    <h3>Payment Confirmed — Waiting to Clear Exit (EXIT_AUTHORIZED)</h3>
    <p><b>{{ state.exit_authorized.vehicle_id }}</b> (Bay {{ state.exit_authorized.bay or 'Pending' }})
       | IR2 Cleared: <b>{{ 'YES' if state.exit_authorized.ir2_cleared else 'WAITING' }}</b>
       — exit barrier is authorized to open.</p>
    <form method="post" action="/sim_exit_clear">
      <button type="submit">Vehicle Cleared Exit (Complete Session)</button>
    </form>
  </div>
  {% endif %}

  <div class="card">
    <h3>SQLite Database: parking_sessions</h3>
    <table>
      <tr>
        <th>ID</th><th>Vehicle</th><th>Bay</th><th>Entry</th>
        <th>Billing Cutoff</th><th>Physical Exit</th>
        <th>Min (Live / Billed)</th><th>Fee (RM)</th><th>Payment</th><th>Session State</th>
      </tr>
      {% for r in rows %}
      <tr>
        <td>{{ r.session_id }}</td>
        <td>{{ r.vehicle_id }}</td>
        <td>{{ r.bay_number if r.bay_number is not none else 'Pending' }}</td>
        <td>{{ r.entry_time }}</td>
        <td>{{ r.billing_time or '-' }}</td>
        <td>{{ r.exit_time or '-' }}</td>
        <td>
          {% if r.session_status == 'ACTIVE' %}
            <span class="live-dur" data-entry-ms="{{ r.entry_ms }}">calculating...</span>
          {% else %}
            {{ '%.1f'|format(r.duration_minutes) if r.duration_minutes is not none else '-' }}
          {% endif %}
        </td>
        <td>{{ '%.2f'|format(r.parking_fee) if r.parking_fee is not none else '-' }}</td>
        <td>{{ r.payment_status }}</td>
        <td><span class="badge st-{{ r.session_status }}">{{ r.session_status }}</span></td>
      </tr>
      {% endfor %}
    </table>
  </div>
</body>
</html>
"""

@app.route("/")
def index():
    with lock:
        bays = list(state["bays"])
        hw_free = state["hw_free"]
        snap = {
            "bays": bays,
            "free_slots": hw_free if (USE_SERIAL and hw_free is not None) else bays.count(0),
            "gate_in": state["gate_in"],
            "gate_out": state["gate_out"],
            "ir1": state["ir1"],
            "ir2": state["ir2"],
            "entry_scan_requested": state["entry_scan_requested"],
            "exit_scan_requested": state["exit_scan_requested"],
            "ai_risk": state["ai_risk"],
            "ai_debug": state["ai_debug"],
            "sim_hour": state["sim_hour"],
            "pending_entry": dict(state["pending_entry"]) if state["pending_entry"] else None,
            "pending_exit": dict(state["pending_exit"]) if state["pending_exit"] else None,
            "exit_authorized": dict(state["exit_authorized"]) if state["exit_authorized"] else None,
            "last_event": state["last_event"],
        }

    return render_template_string(
        HTML,
        state=snap,
        rows=get_sessions(),
        demo=DEMO_TIME_SCALE,
        use_serial=USE_SERIAL,
        server_now_ms=int(time.time() * 1000),
    )

@app.route("/sim_entry", methods=["POST"])
def sim_entry():
    vehicle_id = request.form.get("vehicle_id", "").strip().upper()
    try:
        bay_num = int(request.form.get("bay", 1))
    except ValueError:
        bay_num = 1
    record_entry(vehicle_id, bay_num)
    return redirect(url_for("index"))

@app.route("/sim_exit", methods=["POST"])
def sim_exit():
    vehicle_id = request.form.get("vehicle_id", "").strip().upper()
    prepare_exit(vehicle_id)
    return redirect(url_for("index"))

@app.route("/confirm_pay", methods=["POST"])
def confirm_pay():
    complete_payment(source="Flask Admin")
    return redirect(url_for("index"))

@app.route("/sim_exit_clear", methods=["POST"])
def sim_exit_clear():
    finalize_exit(source="Simulation Exit Cleared")
    return redirect(url_for("index"))

@app.route("/set_hour", methods=["POST"])
def set_hour():
    val = request.form.get("sim_hour", "live")
    with lock:
        state["sim_hour"] = None if val == "live" else int(val)
    sync_all_to_blynk()
    return redirect(url_for("index"))

if __name__ == "__main__":
    init_db()
    if USE_SERIAL:
        import serial
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2)  # Wait for ESP32 boot messages to finish
        threading.Thread(target=serial_read_loop, daemon=True).start()
    sync_all_to_blynk()
    threading.Thread(target=blynk_poll_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
