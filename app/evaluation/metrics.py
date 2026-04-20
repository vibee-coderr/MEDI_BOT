import time
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')


def compute_similarity(query, answer):
    q_emb = model.encode(query)
    a_emb = model.encode(answer)

    similarity = np.dot(q_emb, a_emb)
    return float(similarity)


def evaluate(query, answer, start_time):
    latency = time.time() - start_time
    relevance_score = compute_similarity(query, answer)

    return {
        "latency": round(latency, 3),
        "relevance_score": round(relevance_score, 3)
    }