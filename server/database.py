import sqlite3
import json
import os

DB_PATH = 'claims.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_amount REAL,
            detected_parts TEXT,
            approval_probability REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def log_claim(claim_amount, detected_parts, approval_probability):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO claims (claim_amount, detected_parts, approval_probability)
        VALUES (?, ?, ?)
    ''', (claim_amount, json.dumps(detected_parts), approval_probability))
    conn.commit()
    conn.close()
