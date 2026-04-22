# MedBot Project Documentation

## 🏥 Project Overview

**MedBot** is an **AI-powered Medical Question Answering System** built on **Retrieval Augmented Generation (RAG)** technology. The system is designed to answer medical questions accurately by retrieving relevant medical documents and using an LLM to generate answers based solely on the retrieved context.

**Core Purpose:** Provide accurate, context-based medical answers without hallucination by enforcing strict retrieval-based responses.

---

## 📊 Architecture Overview

```
User Query
    ↓
┌─────────────────────────────────────────┐
│   HYBRID SEARCH (Semantic + Keyword)   │
├─────────────────────────────────────────┤
│ • Semantic Search (Vector Embeddings)   │
│ • Keyword Search (BM25)                 │
│ • Combined Results                      │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│          RERANKING LAYER                │
├─────────────────────────────────────────┤
│ • Score documents by relevance          │
│ • Filter by threshold                   │
│ • Keep top-k documents                  │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│     LLM (Ollama - Phi Model)            │
├─────────────────────────────────────────┤
│ • Generate answer from context          │
│ • Enforce strict instructions           │
│ • No external knowledge allowed         │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│        EVALUATION METRICS               │
├─────────────────────────────────────────┤
│ • Latency (response time)               │
│ • Relevance Score (cosine similarity)   │
└─────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
medbot/
├── ingest.py                      # Data ingestion entry point
├── test_llm.py                    # Testing & demo script
├── requirements.txt               # Python dependencies
├── .env                          # Environment variables
├── data/
│   └── medical.txt               # Medical knowledge base
├── chroma_db/                    # Vector database storage
│   ├── chroma.sqlite3
│   └── [embedding indices]
├── app/
│   ├── api/
│   │   └── routes.py             # FastAPI endpoints (framework)
│   ├── core/                     # (empty) Core utilities
│   ├── evaluation/
│   │   └── metrics.py            # Evaluation metrics
│   └── services/
│       ├── vector_store.py       # Chroma DB + embeddings
│       ├── retriever.py          # BM25 + document loading
│       ├── reranker.py           # Relevance scoring
│       └── rag_pipeline.py       # (empty) Pipeline placeholder
└── venv/                         # Python virtual environment
```

---

## 🔧 Key Components & Technologies

### 1. **Dependencies (requirements.txt)**

```
fastapi              # Web framework
uvicorn              # ASGI server
langchain            # LLM framework
chromadb             # Vector database
sentence-transformers # Embedding models
pypdf                # PDF processing
python-dotenv        # Environment variables
ollama               # Local LLM
rank-bm25            # Keyword search
numpy                # Numerical computing
```

---

## 🎯 Core Services Explained

### 📄 **1. Retriever Service** (`app/services/retriever.py`)

**Purpose:** Load and index medical documents using keyword search.

**Key Components:**
- **BM25 Algorithm:** Keyword-based document ranking (probabilistic relevance framework)
- **Text Splitting:** Documents split into 200-character chunks with 20-character overlap
- **Global State:** Maintains BM25 index and document cache

**How it Works:**
```python
1. Read medical.txt file
2. Split text into manageable chunks (200 chars)
3. Tokenize chunks for BM25 indexing
4. On query: Score all documents using BM25
5. Return top-k (default: 3) matching documents
```

**Functions:**
- `initialize_bm25()`: Load data and build BM25 index
- `bm25_search(query, top_k=3)`: Keyword-based retrieval

---

### 🗂️ **2. Vector Store Service** (`app/services/vector_store.py`)

**Purpose:** Semantic search using embeddings and persistent vector storage.

**Key Technologies:**
- **Embedding Model:** `all-MiniLM-L6-v2` (384-dimensional vectors)
- **Vector Database:** Chroma DB with persistent storage (`./chroma_db`)
- **Collection:** "medical" collection stores all document vectors

**How it Works:**
```python
1. Store Phase:
   - Convert each chunk to embedding using SentenceTransformer
   - Store embedding + original text in Chroma DB
   
2. Search Phase:
   - Convert query to embedding
   - Find top-5 most similar documents (cosine similarity)
   - Return matching documents

3. Hybrid Search:
   - Get semantic results (vector search)
   - Get keyword results (BM25)
   - Combine and deduplicate
```

**Functions:**
- `store_chunks(chunks)`: Embed and store documents
- `search(query)`: Semantic search only
- `hybrid_search(query)`: Combined semantic + keyword search

---

### 🎚️ **3. Reranker Service** (`app/services/reranker.py`)

**Purpose:** Filter and score retrieved documents by relevance.

**Scoring Method:**
- **Cosine Similarity:** Measures angle between query and document embeddings
- **Threshold Filtering:** Only keep documents with score ≥ 0.5
- **Top-K Selection:** Return highest-scored documents (default: 3)

**How it Works:**
```python
1. Encode query to embedding
2. Encode all candidate documents
3. Calculate cosine similarity for each document
4. Filter by threshold (0.5)
5. Sort by score (descending)
6. Return top-3 documents
```

**Functions:**
- `rerank(query, docs, top_k=3, threshold=0.5)`: Score and filter documents

**Why Rerank?**
- Removes noisy results from retrieval
- Improves answer quality
- Ensures only highly relevant context is used

---

### 📊 **4. Evaluation Metrics** (`app/evaluation/metrics.py`)

**Purpose:** Measure system performance and answer quality.

**Metrics Computed:**
1. **Latency:** Time from query to answer (in seconds)
   - Measures system responsiveness
   
2. **Relevance Score:** Cosine similarity between query and answer
   - Range: -1 to 1 (higher = more relevant)
   - Shows if LLM generated semantically related content

**Implementation:**
```python
- Computes embeddings for both query and answer
- Calculates dot product (cosine similarity)
- Returns rounded values for readability
```

---

## 🚀 How the System Works End-to-End

### **Phase 1: Data Ingestion** (`ingest.py`)

```
Step 1: Initialize BM25
   └─ Load medical.txt
   └─ Split into 200-char chunks
   └─ Build BM25 index

Step 2: Store in Vector DB
   └─ Encode each chunk with SentenceTransformer
   └─ Store embeddings in Chroma DB
   └─ Persist to ./chroma_db/

Output: "Data stored successfully!"
```

**Command to Run:**
```bash
python ingest.py
```

---

### **Phase 2: Query Processing** (`test_llm.py`)

**Input:** Medical query (e.g., "What are symptoms of diabetes?")

**Pipeline:**

1. **Hybrid Retrieval**
   ```
   Query: "What are symptoms of diabetes?"
   ├─ Semantic Search: Find 5 docs with similar meaning
   └─ BM25 Search: Find 3 docs matching keywords
   Combined: 8 unique documents
   ```

2. **Reranking**
   ```
   8 documents
   ├─ Score each by relevance (cosine similarity)
   ├─ Filter by threshold (≥0.5)
   └─ Keep top-3: Most relevant documents
   ```

3. **LLM Inference** (Ollama Phi)
   ```
   System Prompt: "Strict medical QA - answer ONLY from context"
   Context: [Top-3 reranked documents]
   Question: "What are symptoms of diabetes?"
   
   Rules Enforced:
   • Answer ONLY from given context
   • NO external knowledge
   • NO medical advice
   • Output truncated to first line
   ```

4. **Evaluation**
   ```
   Metrics Computed:
   • Latency: 2.345 seconds
   • Relevance Score: 0.876 (query-answer similarity)
   ```

**Output:**
```
Retrieval → Reranking → LLM → Metrics
    ↓         ↓         ↓       ↓
 [docs]  [filtered]  [answer] [scores]
```

---

## 📝 File Details

### **ingest.py**
- **Lines:** ~11
- **Function:** Entry point for data pipeline
- **Workflow:** Initialize BM25 → Store chunks in vector DB
- **Output:** Success message

### **test_llm.py**
- **Lines:** ~65
- **Function:** Complete RAG pipeline demonstration
- **Features:**
  - Hybrid search
  - Document reranking
  - LLM inference
  - Performance metrics
  - Answer truncation (safety feature)

### **requirements.txt**
- Lists all Python dependencies
- Total: 10 packages
- Core: FastAPI, LangChain, Chroma, Ollama

### **app/services/retriever.py**
- **Lines:** ~40
- **Exports:** `initialize_bm25()`, `bm25_search()`, global `documents` and `bm25`
- **Key:** BM25Okapi implementation for keyword matching

### **app/services/vector_store.py**
- **Lines:** ~50
- **Features:**
  - Chroma client with persistence
  - Embedding model: `all-MiniLM-L6-v2`
  - Collection: "medical"
  - Semantic + hybrid search

### **app/services/reranker.py**
- **Lines:** ~30
- **Features:**
  - Cosine similarity scoring
  - Threshold filtering (0.5)
  - Efficient batch encoding

### **app/evaluation/metrics.py**
- **Lines:** ~25
- **Computes:** Latency + relevance score
- **Purpose:** Performance monitoring

---

## 🔄 Data Flow Summary

```
medical.txt (raw data)
      ↓
  Chunking (200 chars)
      ↓
    ┌─────────────────────────────────────┐
    │     ├─ BM25 Index (Retriever)       │
    │     └─ Embeddings (Vector Store)    │
    └─────────────────────────────────────┘
             (ingest.py)
      ↓
  Persistent Storage
      ↓
    Query Input
      ↓
  Hybrid Retrieval
      ├─ Semantic (Vector DB query)
      └─ Keyword (BM25 search)
      ↓
  Combined Results
      ↓
  Reranking (filter + score)
      ↓
  Top-3 Documents
      ↓
  LLM Prompt (with strict rules)
      ↓
  Answer Generation
      ↓
  Metrics Calculation
      ↓
  Output (answer + latency + relevance)
```

---

## 🎓 Key Technologies & Why They're Used

| Technology | Purpose | Why? |
|---|---|---|
| **FastAPI** | Web framework | Async, fast, modern |
| **Chroma DB** | Vector storage | Simple, persistent, semantic search |
| **Sentence Transformers** | Embeddings | Fast, compact (384-dim), medical-aware |
| **BM25** | Keyword search | Probabilistic, reliable for keywords |
| **Ollama** | Local LLM | Privacy, no API costs, offline |
| **Phi** | Model choice | Lightweight, medical domain suitable |
| **LangChain** | LLM framework | Abstracts LLM interactions |
| **NumPy** | Calculations | Efficient vector operations |

---

## 🔐 Safety Features

1. **Strict Prompt Instructions**
   - System explicitly tells LLM to use ONLY provided context
   - Rules prevent hallucination

2. **Reranking Filter**
   - Threshold (0.5) removes low-confidence docs
   - Ensures quality input to LLM

3. **Answer Truncation**
   - Splits answer at first newline
   - Prevents multi-paragraph outputs

4. **Local LLM (Ollama)**
   - No data sent to external APIs
   - Full privacy control

---

## 📈 Current Status

### ✅ Implemented
- ✓ Data ingestion pipeline
- ✓ BM25 keyword search
- ✓ Semantic search with embeddings
- ✓ Hybrid retrieval system
- ✓ Document reranking
- ✓ LLM integration (Ollama)
- ✓ Performance metrics
- ✓ Persistent vector storage

### 🔄 In Progress / Planned
- ⚠️ **API Routes** (framework exists, empty)
  - Likely: POST `/query` endpoint to accept questions
  - Would expose hybrid_search → rerank → LLM pipeline
  - Return: answer + metrics
  
- ⚠️ **Core Utilities** (empty folder)
  - Configuration management
  - Logging setup
  - Error handling

---

## 💡 How to Use This System

### **1. Set Up**
```bash
python -m venv venv
source venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

### **2. Prepare Data**
- Place medical documents in `data/medical.txt`
- Run: `python ingest.py`
- This creates/updates vector DB in `chroma_db/`

### **3. Test System**
```bash
python test_llm.py
```
- Tests with: "What are symptoms of diabetes?"
- Shows retrieval, reranking, answer, metrics

### **4. Query System (Once API is complete)**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are symptoms of diabetes?"}'
```

---

## 🎯 System Advantages

1. **Hybrid Search**
   - Captures both semantic meaning AND keyword relevance
   - Better coverage than single search method

2. **Reranking**
   - Removes noisy retrieval results
   - Improves LLM answer quality

3. **Offline/Privacy**
   - Uses local Ollama + embeddings
   - No external API calls
   - No data leakage

4. **Medical-Specific**
   - Strict context-only rules
   - No hallucination
   - Safe for healthcare QA

5. **Measurable**
   - Metrics for latency & relevance
   - Can track performance

---

## 🔮 Future Enhancements

1. **API Development**
   - Complete the routes in `app/api/routes.py`
   - Add endpoint for queries
   - Add batch query support

2. **Advanced Reranking**
   - Cross-encoder models for better scoring
   - Learning-to-rank approaches

3. **Multi-turn Conversations**
   - Maintain conversation history
   - Context-aware follow-ups

4. **Fine-tuning**
   - Fine-tune embedding model on medical data
   - Fine-tune LLM for medical domain

5. **Citation & Sources**
   - Return which documents were used
   - Improve transparency

6. **A/B Testing**
   - Test different LLM models
   - Compare reranking strategies

---

## 📚 Data Pipeline Summary

```
Input Data (medical.txt)
     ↓
Chunking (LangChain RecursiveCharacterTextSplitter)
     ↓
┌────────────────────────────────────────┐
│ BM25 Path          │  Embedding Path   │
├────────────────────────────────────────┤
│ • Tokenize chunks  │ • Encode chunks   │
│ • Build index      │ • Store vectors   │
│ • Score queries    │ • Save to Chroma  │
└────────────────────────────────────────┘
     ↓
Query Time: Hybrid Retrieval
     ↓
Reranking (Filter & Score)
     ↓
LLM Inference (Phi Model via Ollama)
     ↓
Output: Answer + Metrics
```

---

## 📋 Summary

**MedBot** is a sophisticated **Medical QA System** combining:
- **Hybrid Retrieval** (semantic + keyword)
- **Intelligent Reranking** (relevance filtering)
- **Safety-First LLM** (context-only answers)
- **Performance Monitoring** (latency + relevance)

The system prioritizes **accuracy** over breadth, ensuring answers are grounded in retrieved medical documents rather than LLM hallucinations. Perfect for healthcare QA where reliability is critical.

---

**Project created for:** Placement Assignment
**Status:** Core functionality complete, API framework ready for implementation
**Last Updated:** 2026
