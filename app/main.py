from fastapi import FastAPI
from pydantic import BaseModel
import time
import ollama

from app.services.vector_store import hybrid_search
from app.services.reranker import rerank
from app.evaluation.metrics import evaluate

app = FastAPI()


class Query(BaseModel):
    query: str


@app.get("/")
def home():
    return {"message": "Medical RAG API is running"}


@app.post("/chat")
async def chat(q: Query):
    start_time = time.time()

    try:
        results = hybrid_search(q.query)

        if not results:
            return {
                "answer": "I don't know",
                "sources": "No source available",
                "latency": 0.0,
                "relevance_score": 0.0
            }

        # extract text
        raw_docs = [r["text"] for r in results]

        # rerank
        docs = rerank(q.query, raw_docs)

        context = "\n".join(docs)

        prompt = f"""You are a strict medical QA system.

Answer ONLY from the given context.
If answer not found, say: I don't know.

Context:
{context}

Question:
{q.query}

Answer:"""

        response = ollama.chat(
            model='phi',
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response['message']['content'].strip()
        answer = answer.split("\n")[0]

        # 🔥 SAFE SOURCE EXTRACTION
        top_meta = None
        for r in results:
            if r.get("meta"):
                top_meta = r["meta"]
                break

        if top_meta:
            sources = f"{top_meta.get('source', 'unknown')} (page {top_meta.get('page', 'N/A')})"
        else:
            sources = "No source available"

        metrics = evaluate(q.query, answer, start_time)

        return {
            "answer": answer,
            "sources": sources,
            "latency": metrics["latency"],
            "relevance_score": metrics["relevance_score"]
        }

    except Exception as e:
        return {
            "answer": "Error processing request",
            "sources": "N/A",
            "latency": round(time.time() - start_time, 3),
            "relevance_score": 0.0,
            "error": str(e)
        }