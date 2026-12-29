import json
import os
import sys
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pgserver
from fastembed import TextEmbedding
from psycopg import connect

BASE = Path(__file__).parent
PGDATA = os.environ.get("PGSERVER_DATA_DIR", r"D:\life\data\llm-week3-pgdata")
CACHE_DIR = os.environ.get("FASTEMBED_CACHE_DIR", r"D:\life\models\fastembed_cache")
MODEL_NAME = "jinaai/jina-embeddings-v2-base-zh"
TOP_K = 3

question = sys.argv[1] if len(sys.argv) > 1 else "数据库表要素是什么？"


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
query_vector = np.array(next(iter(model.embed([question]))), dtype=np.float32)
q = vector_literal(query_vector)

server = pgserver.get_server(PGDATA)
with connect(server.get_uri()) as conn:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, token_count, sources, text,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (q, q, TOP_K),
        )
        rows = cur.fetchall()

print("问题：", question)
print("Top-" + str(TOP_K) + "（pgvector 余弦距离查询）：")
for rank, (chunk_id, token_count, sources, text, score) in enumerate(rows, start=1):
    print(f"\n{rank}. score={score:.4f} | id={chunk_id} | tokens={token_count}")
    print("sources:")
    for source in sources:
        print("  -", source)
    print("text:", text[:350].replace("\n", " "))
