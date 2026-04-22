import ollama
import time
from app.services.vector_store import hybrid_search
from app.services.reranker import rerank
from app.evaluation.metrics import evaluate

query = "What are symptoms of diabetes?"

start_time = time.time()

# ---------------- RETRIEVAL ----------------
results = hybrid_search(query)

print("\n--- RETRIEVED DOCS (BEFORE RERANK) ---\n")
for r in results:
    print("-", r["text"][:150], "|", r["meta"])

# ---------------- EXTRACT TEXT ----------------
raw_docs = [r["text"] for r in results]

# ---------------- RERANK ----------------
docs = rerank(query, raw_docs)

print("\n--- AFTER RERANK ---\n")
for d in docs:
    print("-", d[:150])

# ---------------- CONTEXT ----------------
context = "\n".join(docs)

# ---------------- PROMPT ----------------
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

# ---------------- LLM ----------------
response = ollama.chat(
    model='phi',
    messages=[{"role": "user", "content": prompt}]
)

answer = response['message']['content'].strip()
answer = answer.split("\n")[0]

# ---------------- SOURCE (🔥 NEW) ----------------top_meta = None

# find first valid metadata
for r in results:
    if r.get("meta"):
        top_meta = r["meta"]
        break

if top_meta:
    source = f"{top_meta.get('source', 'unknown')} (page {top_meta.get('page', 'N/A')})"
else:
    source = "No source available"

# ---------------- METRICS ----------------
metrics = evaluate(query, answer, start_time)

# ---------------- OUTPUT ----------------
print("\n--- RESPONSE ---\n")
print(answer)

print("\n--- SOURCE ---\n")
print(source)

print("\n--- METRICS ---\n")
print(metrics)