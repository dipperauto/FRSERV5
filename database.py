import sqlite3
import os
import numpy as np

DB_PATH = "faces.db"

print("[DB] Inicializando banco de dados:", os.path.abspath(DB_PATH))

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL,
    vector BLOB NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()

print("[DB] Banco pronto")


def create_person_without_name():
    cur.execute("INSERT INTO persons(name) VALUES (NULL)")
    conn.commit()
    pid = cur.lastrowid
    print(f"[DB] Novo person_id criado: {pid}")
    return pid


def add_embedding(person_id, emb):
    emb = np.asarray(emb, dtype=np.float32)
    cur.execute(
        "INSERT INTO embeddings(person_id, vector) VALUES (?, ?)",
        (person_id, emb.tobytes())
    )
    conn.commit()
    print(f"[DB] Embedding salvo para person_id={person_id}")


def load_embeddings():
    cur.execute("""
        SELECT p.id, p.name, e.vector
        FROM persons p
        JOIN embeddings e ON e.person_id = p.id
    """)
    rows = cur.fetchall()

    print(f"[DB] load_embeddings retornou {len(rows)} registros")

    data = []
    for pid, name, blob in rows:
        data.append({
            "person_id": pid,
            "name": name,
            "vector": np.frombuffer(blob, dtype=np.float32)
        })
    return data
