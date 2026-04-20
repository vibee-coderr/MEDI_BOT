from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ---------------- MODEL ----------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------- CHROMA CLIENT ----------------
client = chromadb.Client(
    Settings(
        persist_directory="./chroma_db",
        is_persistent=True   # 🔥 REQUIRED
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

    return results["documents"][0]


# ---------------- HYBRID SEARCH ----------------
def hybrid_search(query):
    from app.services.retriever import bm25_search

    semantic_results = search(query)
    keyword_results = bm25_search(query)

    combined = list(set(semantic_results + keyword_results))
    return combined