import json
import os
from pathlib import Path

import numpy as np
from psycopg import connect

BASE = Path(__file__).parent
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
)
CHUNKS_PATH = BASE / "data" / "chunks.json"
VECTORS_PATH = BASE / "data" / "chunk_vectors.npy"


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
vectors = np.load(VECTORS_PATH)

with connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("DROP TABLE IF EXISTS chunks")
        cur.execute(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                text TEXT NOT NULL,
                sources JSONB NOT NULL,
                record_ids JSONB NOT NULL,
                token_count INTEGER NOT NULL,
                embedding vector(768) NOT NULL
            )
            """
        )

        for chunk, vector in zip(chunks, vectors):
            cur.execute(
                """
                INSERT INTO chunks
                    (id, source_file, text, sources, record_ids, token_count, embedding)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::vector)
                """,
                (
                    chunk["id"],
                    chunk["source_file"],
                    chunk["text"],
                    json.dumps(chunk["sources"], ensure_ascii=False),
                    json.dumps(chunk["record_ids"], ensure_ascii=False),
                    chunk["token_count"],
                    vector_literal(vector),
                ),
            )

    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT current_database(), current_user")
        print("connected:", cur.fetchone())
        cur.execute("SELECT count(*) FROM chunks")
        print("rows in chunks:", cur.fetchone()[0])
        cur.execute("SELECT id, token_count, vector_dims(embedding) FROM chunks ORDER BY id LIMIT 3")
        print("first rows:", cur.fetchall())
