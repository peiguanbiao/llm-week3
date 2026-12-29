import json
import os
import sys
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from fastembed import TextEmbedding

BASE = Path(__file__).parent
CHUNKS_PATH = BASE / "data" / "chunks.json"
VECTORS_PATH = BASE / "data" / "chunk_vectors.npy"
CACHE_DIR = os.environ.get("FASTEMBED_CACHE_DIR", r"D:\life\models\fastembed_cache")
MODEL_NAME = "jinaai/jina-embeddings-v2-base-zh"
TOP_K = 3

question = sys.argv[1] if len(sys.argv) > 1 else "数据库表要素是什么？"

chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
vectors = np.load(VECTORS_PATH)

model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
query_vector = np.array(next(iter(model.embed([question]))), dtype=np.float32)

# cosine(query, each chunk) = (chunk @ query) / (|chunk| * |query|)
chunk_norms = np.linalg.norm(vectors, axis=1)
query_norm = np.linalg.norm(query_vector)
scores = (vectors @ query_vector) / (chunk_norms * query_norm)

top_indices = np.argsort(scores)[::-1][:TOP_K]

print("问题：", question)
print("Top-" + str(TOP_K) + "：")
for rank, index in enumerate(top_indices, start=1):
    chunk = chunks[int(index)]
    print(f"\n{rank}. score={scores[index]:.4f} | id={chunk['id']} | tokens={chunk['token_count']}")
    print("sources:")
    for source in chunk["sources"]:
        print("  -", source)
    print("text:", chunk["text"][:350].replace("\n", " "))
