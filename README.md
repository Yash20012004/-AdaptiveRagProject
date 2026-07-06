# 🧭 AdaptiveRAG

**A query-aware Retrieval-Augmented Generation system with adaptive complexity routing, multi-hop reasoning, and cross-encoder re-ranking.**

AdaptiveRAG is a Minor/Major Project (B.Tech CSE) that addresses a known limitation of standard RAG pipelines: they apply the same fixed, single-hop retrieval strategy to every query — wasting latency and cost on simple fact lookups while still failing on compositional, multi-hop questions. AdaptiveRAG classifies each incoming query's complexity and routes it to the cheapest pipeline tier capable of answering it correctly:

| Tier | Strategy | Example query |
|---|---|---|
| 🟢 **Simple** | Direct retrieval, no rewrite, no rerank | "When was Elon Musk born?" |
| 🟡 **Moderate** | Query rewriting + cross-encoder re-ranking | "What does SpaceX aim to achieve?" |
| 🔴 **Complex** | Multi-hop decomposition + iterative retrieval | "What is the relationship between Tesla and the person who founded SpaceX?" |

This follows the routing philosophy of **Adaptive-RAG** (Jeong et al., NAACL 2024), with query rewriting and cross-encoder re-ranking folded into every tier — which the original Adaptive-RAG paper does not do.

---

## 📐 Architecture

```
                              User Query
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │  Complexity Classifier   │   src/adaptive/complexity_classifier.py
                    │  (LLM or heuristic)      │
                    └─────────────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
        🟢 SIMPLE            🟡 MODERATE          🔴 COMPLEX
     direct retrieval    rewrite + rerank     decompose + iterate
              │                   │                   │
              └───────────────────┴───────────────────┘
                                  │
                                  ▼
                            Final Answer
```

Built on: **LangChain** · **FAISS** · **sentence-transformers** · **cross-encoder/ms-marco-MiniLM-L-6-v2** · **OpenAI / Ollama** · **Streamlit** · **RAGAS**

---

## 📁 Project Structure

```
AdaptiveRAG/
│
├── data/                          # Not committed — see .gitignore
│   ├── raw/                       # Original source documents
│   ├── processed/                 # Chunked/cleaned documents
│   └── sample_queries.json        # Test queries for evaluation
│
├── docs/
│   ├── synopsis.pdf               # College submission document
│   ├── literature_review.md
│   └── references.bib
│
├── src/
│   ├── ingestion/                 # Load → chunk → embed
│   │   ├── loader.py              #   .txt / .pdf / directory / raw-string loaders
│   │   ├── chunker.py             #   RecursiveCharacterTextSplitter wrapper
│   │   └── embedder.py            #   sentence-transformers embedding model
│   │
│   ├── retrieval/                 # The three pipeline tiers' building blocks
│   │   ├── vector_store.py        #   FAISS build/save/load/search
│   │   ├── query_rewriter.py      #   LLM-based query rewriting (Moderate tier)
│   │   ├── reranker.py            #   Cross-encoder re-ranking (Moderate + Complex)
│   │   └── multihop.py            #   Decompose → iterate → refine → synthesize (Complex tier)
│   │
│   ├── adaptive/                  # ★ The actual novel contribution
│   │   ├── complexity_classifier.py  #   LLM + heuristic classifiers, ComplexityTier enum
│   │   └── strategy_selector.py      #   AdaptiveRAG router — ties everything together
│   │
│   ├── generation/
│   │   ├── llm_handler.py         #   get_llm() — OpenAI/Ollama provider switching
│   │   └── prompt_templates.py    #   Every prompt in the project, one source of truth
│   │
│   └── evaluation/
│       ├── ragas_eval.py          #   RAGAS wrapper — faithfulness, relevancy, precision, recall
│       └── metrics.py             #   Latency stats, routing accuracy, token F1 (no API calls)
│
├── app/
│   ├── streamlit_app.py           # Chat interface — run with `streamlit run app/streamlit_app.py`
│   ├── components/
│   │   ├── sidebar.py             #   Provider/model picker, routing toggles, retrieval sliders
│   │   └── chat_ui.py             #   Chat history + per-answer routing debug expander
│   └── assets/
│
├── notebooks/                     # Week-by-week experiments — see "Notebooks" below
│   ├── 01_baseline_rag.ipynb
│   ├── 02_query_rewriting.ipynb
│   ├── 03_multihop.ipynb
│   └── 04_evaluation.ipynb
│
├── tests/
│   ├── conftest.py                # Shared fixtures: FakeLLM, sample_documents, etc.
│   ├── test_retrieval.py          # vector_store.py + query_rewriter.py
│   ├── test_reranker.py           # Real cross-encoder behavior
│   └── test_pipeline.py           # End-to-end: MultiHopRetriever + AdaptiveRAG
│
├── configs/
│   └── config.yaml                # Single reference for every default value in src/
│
├── .env.example                   # Copy to .env and fill in your real API key
├── .gitignore
├── requirements.txt
└── README.md                      # You are here
```

---

## 🚀 Quickstart

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd AdaptiveRAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API access

```bash
cp .env.example .env
```

Edit `.env` and set your OpenAI key:

```
OPENAI_API_KEY=sk-your-real-key-here
```

*(Or skip this and use the Ollama provider instead — see [LLM Providers](#-llm-providers) below.)*

### 3. Run the notebooks (recommended first step)

```bash
jupyter notebook notebooks/01_baseline_rag.ipynb
```

Run notebooks **in order** — each one depends on the FAISS index and result JSON files saved by the previous one:

| Notebook | Builds | Depends on |
|---|---|---|
| `01_baseline_rag.ipynb` | FAISS index, baseline RAG, `baseline_results.json` | — |
| `02_query_rewriting.ipynb` | Query rewriter, cross-encoder re-ranker, ablation study | Notebook 01's FAISS index |
| `03_multihop.ipynb` | Query decomposition, iterative retrieval | Notebooks 01–02 |
| `04_evaluation.ipynb` | Complexity classifier, full `AdaptiveRAG` router, 4-way comparison + chart | Notebooks 01–03 |

### 4. Run the Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

Opens a chat interface where you can ask questions and see, per answer, which tier (🟢/🟡/🔴) it was routed to, the latency, and the retrieved context — useful for live demos and vivas.

### 5. Run tests

```bash
pytest tests/ -v
```

---

## 🤖 LLM Providers

AdaptiveRAG supports two interchangeable providers via `src/generation/llm_handler.py`:

**OpenAI** (default):
```python
from src.generation.llm_handler import get_llm
llm = get_llm(provider="openai", model_name="gpt-3.5-turbo")
```
Requires `OPENAI_API_KEY` in `.env`.

**Ollama** (local, free, no API key):
```bash
ollama serve
ollama pull llama3
```
```python
llm = get_llm(provider="ollama", model_name="llama3")
```

---

## 🧩 Using AdaptiveRAG Programmatically

```python
from src.ingestion.loader import load_directory
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import build_index, get_retriever
from src.generation.llm_handler import get_llm
from src.adaptive.strategy_selector import AdaptiveRAG

# 1. Ingest your documents
docs = load_directory("data/raw/")
chunks = chunk_documents(docs)
vector_store = build_index(chunks, save_path="data/faiss_index")
retriever = get_retriever(vector_store, top_k=10)

# 2. Initialize the LLM
llm = get_llm(provider="openai")

# 3. Build the router and ask questions
adaptive_rag = AdaptiveRAG(llm=llm, retriever=retriever)
result = adaptive_rag.run("What is the relationship between Tesla and the person who founded SpaceX?")

print(result.tier)              # ComplexityTier.COMPLEX
print(result.answer)
print(result.sub_questions)     # populated only for the Complex tier
print(result.latency_seconds)
```

---

## 📊 Evaluation

Pipelines are evaluated with **RAGAS** (reference-free RAG metrics) plus custom latency/routing metrics:

```python
from src.evaluation.ragas_eval import evaluate_pipeline_results, compare_pipelines
from src.evaluation.metrics import latency_stats, routing_accuracy

summary = evaluate_pipeline_results(results, pipeline_name="AdaptiveRAG")
# {'pipeline': 'AdaptiveRAG', 'faithfulness': 0.87, 'answer_relevancy': 0.91, ...}
```

| Metric | What it measures |
|---|---|
| **Faithfulness** | Is the answer grounded in retrieved context (no hallucination)? |
| **Answer Relevancy** | Does the answer actually address the question? |
| **Context Precision** | Are retrieved chunks useful, or mostly noise? |
| **Context Recall** | Did retrieval surface everything needed to answer? |
| **Latency** (custom) | End-to-end time per query, broken down by routing tier |
| **Routing Accuracy** (custom) | Did the classifier route to the expected tier? |

The central empirical claim (see `notebooks/04_evaluation.ipynb`, Section 12): **AdaptiveRAG should match Always-Complex's quality on queries that need it, while matching Always-Simple's latency on queries that don't** — getting most of the benefit of expensive multi-hop retrieval at a fraction of the average cost.

---

## 📚 Key References

| Component | Paper |
|---|---|
| Foundational RAG | Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"*, NeurIPS 2020 |
| Query Rewriting | Ma et al., *"Query Rewriting in Retrieval-Augmented Large Language Models"*, EMNLP 2023 |
| Adaptive Routing | Jeong et al., *"Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity"*, NAACL 2024 |
| Multi-Hop Retrieval | Tang & Yang, *"MultiHop-RAG"*, 2024; Liu et al., *"HopRAG"*, ACL 2025 Findings |
| Evaluation | RAGAS — reference-free RAG assessment framework |

Full literature review: `docs/literature_review.md`

---

## ⚠️ Known Limitations

- Demo corpus (used in notebooks/app) is a small set of Musk/Tesla/SpaceX/ISS/RAG facts — swap in a real document set via `load_directory("data/raw/")` for production use
- The complexity classifier is a prompted LLM call by default — adds its own latency; `use_heuristic_classifier=True` trades some accuracy for zero extra latency
- Test set sizes in the notebooks (5–15 queries) are small for illustration; a real benchmark should use the full HotpotQA dev set (7,400+ examples)
- `src/retrieval/query_rewriter.py`, `multihop.py`, and `src/adaptive/complexity_classifier.py` currently each define their own copy of prompt strings inline, written before `src/generation/prompt_templates.py` existed — functionally identical, but not yet consolidated to import from the single source of truth

## 🔭 Future Work

- Replace the prompted LLM classifier with a fine-tuned DistilBERT/T5-small model for lower routing latency
- Full benchmark on HotpotQA's dev set for publishable numbers
- Add a "no retrieval needed" tier for queries answerable from the LLM's parametric knowledge alone
- Self-RAG-style self-reflection: let the model decide mid-generation whether more retrieval is needed

---

## 🧪 Tech Stack

`LangChain` · `LlamaIndex`-compatible patterns · `FAISS` · `sentence-transformers` · `cross-encoder/ms-marco-MiniLM-L-6-v2` · `Ollama` / `OpenAI` · `Streamlit` · `RAGAS` · `pytest`

---

## 📄 License

Academic project — Minor/Major Project submission, B.Tech CSE.
