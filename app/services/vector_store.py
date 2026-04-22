from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ---------------- MODEL ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------- CHROMA CLIENT ----------------
client = chromadb.Client(
    Settings(
        persist_directory="./chroma_db",
        is_persistent=True
    )
)

collection = client.get_or_create_collection(name="medical")


# ---------------- STORE ----------------
def store_chunks(chunks):
    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[str(i)]
        )


# ---------------- SEMANTIC SEARCH ----------------
def search(query):
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0] if "metadatas" in results else [{}]*len(docs)

    return list(zip(docs, metas))  # list of strings


# ---------------- HYBRID SEARCH ----------------
def hybrid_search(query):
    from app.services.retriever import bm25_search

    semantic_results = search(query)  # [(text, meta)]

    bm25_results = bm25_search(query)  # [{"text":..., "meta":...}]

    # convert both to same format
    semantic = [{"text": t, "meta": m} for t, m in semantic_results]
    keyword = bm25_results

    # merge
    combined = semantic + keyword

    # remove duplicates by text
    seen = set()
    unique = []
    for item in combined:
        if item["text"] not in seen:
            seen.add(item["text"])
            unique.append(item)

    return unique