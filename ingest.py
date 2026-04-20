from app.services.retriever import initialize_bm25
from app.services.vector_store import store_chunks

# initialize BM25 + get chunks
initialize_bm25()

# import documents from retriever
from app.services.retriever import documents

# store into vector DB
store_chunks(documents)

print("Data stored successfully!")