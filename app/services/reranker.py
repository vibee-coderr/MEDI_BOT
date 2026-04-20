from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def rerank(query, docs, top_k=3, threshold=0.5):
    query_embedding = model.encode(query)

    # 🔥 encode all docs once
    doc_embeddings = model.encode(docs)

    scored_docs = []

    for doc, doc_emb in zip(docs, doc_embeddings):
        score = float(np.dot(query_embedding, doc_emb))

        if score >= threshold:
            scored_docs.append((doc, score))

    ranked = sorted(scored_docs, key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in ranked[:top_k]]