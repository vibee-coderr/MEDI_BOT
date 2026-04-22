from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
import os

bm25 = None
documents = []
metadata = []   # 🔥 for future source tracking


# ---------------- SPLITTER ----------------
def get_splitter(chunk_size=400, overlap=50):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )


# ---------------- LOAD TXT ----------------
def load_txt(path):
    if not os.path.exists(path):
        print(f"TXT file not found: {path}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = get_splitter(200, 20)
    chunks = splitter.split_text(text)

    return chunks


# ---------------- LOAD PDF ----------------
def load_pdf(path):
    if not os.path.exists(path):
        print(f"PDF file not found: {path}")
        return [], []

    loader = PyPDFLoader(path)
    docs = loader.load()

    splitter = get_splitter(500, 50)
    chunks = splitter.split_documents(docs)

    texts = []
    metas = []

    for doc in chunks:
        texts.append(doc.page_content)

        # 🔥 store metadata (page number)
        metas.append({
            "source": path,
            "page": doc.metadata.get("page", None)
        })

    return texts, metas


# ---------------- INIT BM25 ----------------
def initialize_bm25():
    global bm25, documents, metadata

    documents = []
    metadata = []

    # 🔹 Load TXT
    txt_data = load_txt("data/medical.txt")
    documents.extend(txt_data)
    metadata.extend([{"source": "medical.txt"}] * len(txt_data))

    # 🔹 Load ALL PDFs in folder
    pdf_folder = "data"
    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            path = os.path.join(pdf_folder, file)
            pdf_texts, pdf_metas = load_pdf(path)

            documents.extend(pdf_texts)
            metadata.extend(pdf_metas)

    if not documents:
        raise ValueError("No documents loaded. Check your data folder.")

    tokenized_docs = [doc.split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)


# ---------------- BM25 SEARCH ----------------
def bm25_search(query, top_k=3):
    global bm25, documents, metadata

    if bm25 is None:
        initialize_bm25()

    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []
    for i in top_indices:
        results.append({
            "text": documents[i],
            "meta": metadata[i]
        })

    return results