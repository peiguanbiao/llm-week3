import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from fastembed import TextEmbedding

docs = [
    "财政支付是指财政资金根据预算安排直接支付给收款人。",
    "国库集中支付制度下，财政资金如何拨付？",
    "预算单位应当在批准额度内编制用款计划。",
    "杭州今天的天气怎么样？",
    "差旅报销单据应填写金额、日期和事由。",
]
query = "财政资金直接支付给最终收款人，这是什么制度？"

model = TextEmbedding(
    model_name="BAAI/bge-small-zh-v1.5",
    cache_dir=r"D:\life\models\fastembed_cache",
)
doc_vectors = list(model.embed(docs))
query_vector = list(model.embed([query]))[0]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


scores = [cosine(query_vector, vector) for vector in doc_vectors]
ranking = sorted(zip(scores, docs), key=lambda item: item[0], reverse=True)

print("问题：", query)
print("\nTop-k 检索结果：")
for rank, (score, text) in enumerate(ranking, start=1):
    print(f"{rank}. score={score:.4f} | {text}")
