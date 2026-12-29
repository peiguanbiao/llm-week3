import json
import os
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

chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
texts = [chunk["text"] for chunk in chunks]

print("loading model:", MODEL_NAME)
model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)

print("embedding", len(texts), "chunks ...")
vectors = np.array(list(model.embed(texts, batch_size=16)), dtype=np.float32)
np.save(VECTORS_PATH, vectors)

print("chunks:", len(chunks))
print("vectors shape:", vectors.shape)
print("dtype:", vectors.dtype)
print("mean norm:", round(float(np.linalg.norm(vectors, axis=1).mean()), 4))
print("saved:", VECTORS_PATH)
