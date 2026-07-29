# 🏢 Insurellm Expert Assistant

A RAG assistant built end-to-end over a fictional insurance company's internal knowledge base - company docs, contracts, employee records, and product information. Built as a demo project covering the full RAG lifecycle: 
**incremental ingestion, conversational retrieval, reranking, and quantitative evaluation.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![ChromaDB](https://img.shields.io/badge/vector--store-ChromaDB-orange)
![Gradio](https://img.shields.io/badge/UI-Gradio-fca121)

---

## 🚀 Features

- **Incremental ingestion:** Adding a new document only requires embedding that document, avoiding a full re-index of the knowledge base.
- **Two-stage, inspectable pipeline:** Chunking and embedding are separated (`chunks.json` → ChromaDB) for easier inspection and debugging.
- **Local embeddings, cloud generation:** Embeddings run locally via Ollama (`nomic-embed-text`), while GPT-4.1-nano is used for answer generation.
- **Conversational query rewriting:** Follow-up questions ("What about its pricing?") are rewritten into standalone questions using chat history.
- **Optional LLM-based reranking:** A configurable toggle (`ENABLE_RERANKING`) widens retrieval to 20 candidates and reranks them down to the most relevant 5.
- **Source citations:** Every answer is accompanied by the retrieved chunks and their originating source files.
- **Evaluation suite:** 150 hand-crafted test questions across 7 categories, evaluated using retrieval metrics (MRR, nDCG, keyword coverage) and LLM-as-a-judge scoring (accuracy, completeness, relevance).

---

## 🧠 Architecture

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion - implementation/ingest.py"]
        direction TB
        KB[Markdown Knowledge Base] --> CHUNK["Stage 1: Chunk<br/>RecursiveCharacterTextSplitter"]
        CHUNK --> CJSON[("chunks.json")]
        CJSON --> EMBED["Stage 2: Embed<br/>Ollama nomic-embed-text"]
        EMBED --> CHROMA[("ChromaDB")]
        MANIFEST[("manifest.json")] -. Incremental Updates .-> CHUNK
    end

    subgraph Query["💬 Answer - implementation/answer.py"]
        direction TB
        Q[User Question] --> CONDENSE{History exists?}
        CONDENSE -->|yes| REWRITE[Rewrite follow-up question into a standalone question]
        CONDENSE -->|no| ASIS[Use original question]
        REWRITE --> RETRIEVE
        ASIS --> RETRIEVE["Retrieve Relevant Chunks from ChromaDB"]
        RETRIEVE --> RERANK["Optional LLM Reranking"]
        RERANK --> CTX[Build Context + Citations]
        CTX --> LLM["GPT-4.1-nano"]
        LLM --> ANSWER[Answer + Sources]
    end

    CHROMA --> RETRIEVE
```

---

## 📁 Project Structure

```text
insurance-intelligence-assistant/
├── app.py                      # Gradio chat application
├── evaluator.py                # Gradio evaluation dashboard
│
├── implementation/
│   ├── ingest.py               # Ingestion pipeline (chunking, embeddings, ChromaDB)
│   └── answer.py               # RAG pipeline (retrieval, query rewriting, reranking, generation)
│
├── evaluation/
│   ├── eval.py                 # Retrieval and answer evaluation logic
│   ├── test.py                 # TestQuestion schema and test loader
│   └── tests.jsonl             # 150 test questions across 7 categories
│
├── data/
│   ├── knowledge-base/
│   │   ├── company/
│   │   ├── contracts/
│   │   ├── employees/
│   │   └── products/
│   │
│   └── processed/
│       ├── chunks.json         # Materialized chunk dataset
│       └── manifest.json       # File hashes for incremental ingestion
│
└── vector_db/
    └── chroma/                 # Persistent ChromaDB vector store
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---------|------------|
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `nomic-embed-text:v1.5` via **Ollama** (local) |
| Vector Store | **ChromaDB** (persistent vector database) |
| Generation | **GPT-4.1-nano** via **OpenAI** |
| Retrieval Framework | **LangChain** (`langchain-chroma`, `langchain-openai`) |
| UI | **Gradio** (`Blocks`, `Chatbot`) |
| Evaluation | Retrieval metrics (MRR, nDCG, Keyword Coverage) and **LLM-as-a-Judge** scoring |

---

## ⚙️ Configuration

Key settings in `implementation/answer.py`:

| Setting | Default | Effect |
|----------|----------|----------|
| `ENABLE_RERANKING` | `False` | Enables LLM-based reranking. Retrieves 20 candidate chunks and reranks them down to the top 5 before answer generation. |
| `TOP_K` | `5` | Number of retrieved chunks passed to the LLM as context. |
| `RERANK_FETCH_K` | `20` | Number of candidate chunks retrieved before reranking. Used only when `ENABLE_RERANKING=True`. |

> **Note:** Reranking can improve retrieval quality for complex or multi-document questions, but adds an additional LLM call per query.

---

## 💻 Getting Started

### Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com) installed and running locally
- An OpenAI API key

Pull the embedding model:

```bash
ollama pull nomic-embed-text:v1.5
```

### Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

# 2. Install dependencies
pip install langchain-core langchain-text-splitters langchain-chroma langchain-ollama langchain-openai chromadb ollama tqdm gradio python-dotenv litellm pydantic

# 3. Add your OpenAI API key
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

### Run

```bash
# Build or update the vector database
python -m implementation.ingest

# Launch the chat assistant
python app.py

# Launch the evaluation dashboard
python evaluator.py
```

---

## 📊 Evaluation Results

Scored across **150 test questions** spanning 7 categories (`direct_fact`, `temporal`, `numerical`, `relationship`, `comparative`, `spanning`, `holistic`):

| Metric | Score |
|---|---|
| Mean Reciprocal Rank (MRR) | 0.85 |
| Normalized DCG (nDCG) | 0.83 |
| Keyword Coverage | 94.9% |
| Answer Accuracy | 4.49 / 5 |
| Answer Completeness | 4.15 / 5 |
| Answer Relevance | 4.77 / 5 |

### Metric Notes

- **MRR:** How high the first relevant result appears in retrieval.
- **nDCG:** Overall quality and ordering of retrieved results.
- **Keyword Coverage:** Percentage of expected keywords found in retrieved chunks.
- **Accuracy:** Factual correctness of the generated answer.
- **Completeness:** How much of the expected answer was covered.
- **Relevance:** How directly the answer addressed the question.

### Key Findings

**What the breakdown showed?**  
`direct_fact` and `temporal` questions performed best, with retrieval metrics near ceiling. `holistic` and `spanning` questions were consistently more challenging because they require synthesizing information across multiple chunks rather than retrieving a single highly relevant passage.

**Why query rewriting and reranking were explored?**  
Follow-up questions often contain ambiguous references ("her", "it", "that product"), which can hurt retrieval quality. Query rewriting converts these into standalone questions before retrieval, while reranking attempts to promote chunks that are useful for answering broader, multi-document questions. Evaluation showed that these techniques can improve certain conversational and synthesis-heavy queries, though gains were not universal across all test categories.

---

## 🔍 How a Question Gets Answered

1. **Condense:** If there's conversation history, the follow-up question is rewritten into a standalone question (e.g. "What about its pricing?" → "What is Carllm's pricing?").
2. **Retrieve:** The standalone question is embedded and matched against ChromaDB, pulling the top 20 candidate chunks if reranking is enabled, or the top 5 directly otherwise.
3. **Re-rank *(optional)*:** When enabled, an LLM re-scores those 20 candidates against the question and keeps the best 5.
4. **Build context:** The 5 chunks are formatted into a single context block, each tagged with its source file.
5. **Generate:** The system prompt, conversation history, context, and rewritten question are sent to GPT-4.1-nano, which produces an answer.
6. **Cite:** The retrieved chunks are shown alongside the answer in the UI, so every response is traceable to its source.

---

## 🔭 Possible Future Improvements

- **Hybrid search (BM25 + vector):** Combine keyword and semantic retrieval to improve exact-match queries involving names, dates, contract IDs, and numerical values.
- **Cross-encoder reranker:** Replace the current LLM-based reranker with a dedicated reranking model for lower latency, lower cost, and more consistent retrieval quality.
- **Adaptive chunking:** Apply different chunking strategies based on document type; for example, keeping small employee or contract records intact while chunking larger documents.

These were deliberately left out of this version to keep the project focused and avoid adding LLM calls, dependencies, and complexity.

---

## 📄 License

This project is provided for educational and demonstration purposes.

<div align="center">

**⭐ If you found this project useful, consider starring the repository.**

---
</div>
