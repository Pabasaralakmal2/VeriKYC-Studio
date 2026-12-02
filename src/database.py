import sqlite3, json, os, shutil
from datetime import datetime
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "kyc_database.db")
REG_FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
AUDIT_FACES_DIR = os.path.join(BASE_DIR, "audit_captures")

def init_db():
    os.makedirs(REG_FACES_DIR, exist_ok=True)
    os.makedirs(AUDIT_FACES_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY, name TEXT NOT NULL, notes TEXT DEFAULT '',
        group_tag TEXT DEFAULT 'Standard', embedding TEXT NOT NULL,
        ref_image_path TEXT DEFAULT '', created_at TEXT NOT NULL DEFAULT '')""")
    c.execute("PRAGMA table_info(users)")
    ucols = {r[1] for r in c.fetchall()}
    for col in ["notes", "group_tag", "ref_image_path", "created_at"]:
        if col not in ucols:
            c.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT DEFAULT ''")
    c.execute("""CREATE TABLE IF NOT EXISTS verification_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
        user_name TEXT NOT NULL, attempt_num INTEGER NOT NULL DEFAULT 1,
        cosine_score REAL NOT NULL, l2_distance REAL NOT NULL,
        high_thresh REAL NOT NULL, low_thresh REAL NOT NULL,
        ai_decision TEXT NOT NULL, selfie_image_path TEXT,
        officer_status TEXT NOT NULL DEFAULT 'PENDING',
        officer_note TEXT DEFAULT '', created_at TEXT NOT NULL, reviewed_at TEXT)""")
    c.execute("PRAGMA table_info(verification_logs)")
    if "attempt_num" not in {r[1] for r in c.fetchall()}:
        c.execute("ALTER TABLE verification_logs ADD COLUMN attempt_num INTEGER NOT NULL DEFAULT 1")
    conn.commit()
    conn.close()

def save_user(user_id, name, notes, group_tag, embedding, ref_image_path):
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("INSERT OR REPLACE INTO users VALUES (?,?,?,?,?,?,?)",
        (user_id, name, notes, group_tag, json.dumps(embedding.flatten().tolist()), ref_image_path, now))
    conn.commit()
    conn.close()

def get_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT user_id,name,notes,group_tag,embedding,ref_image_path,created_at FROM users WHERE user_id=?", (user_id,)).fetchone()
    conn.close()
    if not row: return None
    return {"user_id": row[0], "name": row[1], "notes": row[2], "group_tag": row[3] or "Standard",
            "embedding": np.array(json.loads(row[4]), dtype=np.float32).reshape(1, -1),
            "ref_image_path": row[5], "created_at": row[6]}

def list_users():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT user_id,name,notes,group_tag,ref_image_path,created_at FROM users ORDER BY created_at DESC").fetchall()
    conn.close()
    return rows

def delete_user(user_id):
    u = get_user(user_id)
    if u and u["ref_image_path"] and os.path.exists(u["ref_image_path"]): os.remove(u["ref_image_path"])
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM users WHERE user_id=?", (user_id,))
    conn.commit()
    conn.close()

def count_user_attempts(user_id):
    conn = sqlite3.connect(DB_PATH)
    cnt = int(conn.execute("SELECT COUNT(*) FROM verification_logs WHERE user_id=?", (user_id,)).fetchone()[0])
    conn.close()
    return cnt

def log_verification(user_id, user_name, cosine_score, l2_distance, high_thresh, low_thresh, ai_decision, selfie_image_path):
    att = count_user_attempts(user_id) + 1
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute("""INSERT INTO verification_logs
        (user_id,user_name,attempt_num,cosine_score,l2_distance,high_thresh,low_thresh,ai_decision,selfie_image_path,officer_status,created_at)
        VALUES (?,?,?,?,?,?,?,?,?,'PENDING',?)""",
        (user_id, user_name, att, cosine_score, l2_distance, high_thresh, low_thresh, ai_decision, selfie_image_path, now))
    lid = cur.lastrowid
    conn.commit()
    conn.close()
    return lid, att

def get_logs(status_filter="ALL"):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if status_filter == "ALL": c.execute("SELECT * FROM verification_logs ORDER BY log_id DESC")
    else: c.execute("SELECT * FROM verification_logs WHERE officer_status=? ORDER BY log_id DESC", (status_filter,))
    cols = [d[0] for d in c.description]
    rows = [dict(zip(cols, r)) for r in c.fetchall()]
    conn.close()
    return rows

def update_officer_decision(log_id, status, note):
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("UPDATE verification_logs SET officer_status=?, officer_note=?, reviewed_at=? WHERE log_id=?", (status, note, now, log_id))
    conn.commit()
    conn.close()

def purge_all_data():
    if os.path.exists(DB_PATH): os.remove(DB_PATH)
    for f in [REG_FACES_DIR, AUDIT_FACES_DIR]:
        if os.path.exists(f): shutil.rmtree(f)
    init_db()
