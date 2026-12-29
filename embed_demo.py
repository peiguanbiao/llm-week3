import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from fastembed import TextEmbedding

texts = [
    "财政支付是指财政资金根据预算安排直接支付给收款人。",
    "国库集中支付制度下，财政资金如何拨付？",
    "国库会直接把财政资金付给最终收款人吗？",
]

model = TextEmbedding(
    model_name="BAAI/bge-small-zh-v1.5",
    cache_dir=r"D:\life\models\fastembed_cache",
)
vectors = list(model.embed(texts))

print("向量数量:", len(vectors))
print("向量维度:", len(vectors[0]))
print("第一句前 5 个数字:", [round(float(x), 4) for x in vectors[0][:5]])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


print("句0 vs 句1（主题相近）:", round(cosine(vectors[0], vectors[1]), 4))
print("句0 vs 句2（天气无关）:", round(cosine(vectors[0], vectors[2]), 4))
print("句1 vs 句2（天气无关）:", round(cosine(vectors[1], vectors[2]), 4))
