import ollama
import time
from app.services.vector_store import hybrid_search
from app.services.reranker import rerank
from app.evaluation.metrics import evaluate

query = "What are symptoms of diabetes?"

start_time = time.time()

# retrieval
raw_docs = hybrid_search(query)

print("\n--- RETRIEVED DOCS (BEFORE RERANK) ---\n")
for d in raw_docs:
    print("-", d)

# rerank
docs = rerank(query, raw_docs)

print("\n--- AFTER RERANK ---\n")
for d in docs:
    print("-", d)

context = "\n".join(docs)

prompt = f"""
You are a strict medical QA system.

Rules:
1. Answer ONLY from the given context.
2. Do NOT add any extra knowledge.
3. Do NOT give advice.
4. Do NOT explain beyond the context.
5. Output ONLY the exact answer.

If answer not found, output exactly: I don't know.

Context:
{context}

Question:
{query}

Answer:
"""

response = ollama.chat(
    model='phi',
    messages=[{"role": "user", "content": prompt}]
)
answer = response['message']['content'].strip()

# 🔥 enforce truncation (simple guard)
answer = answer.split("\n")[0]

metrics = evaluate(query, answer, start_time)

print("\n--- RESPONSE ---\n")
print(answer)

print("\n--- METRICS ---\n")
print(metrics)