from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

bm25 = None
documents = []


def initialize_bm25():
    global bm25, documents

    with open("data/medical.txt", "r", encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    chunks = splitter.split_text(text)

    documents = chunks
    tokenized_docs = [chunk.split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_docs)


def bm25_search(query, top_k=3):
    global bm25, documents

    if bm25 is None:
        initialize_bm25()

    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    return [documents[i] for i in top_indices]