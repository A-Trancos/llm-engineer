# LLM Engineer

A structured learning project covering core LLM engineering techniques: prompting, retrieval-augmented generation (RAG), agent systems with LangGraph, and quantized fine-tuning with QLoRA. Everything runs locally using Ollama and open-source models.

## Overview

This project implements a comprehensive LLM engineering curriculum through four progressive notebooks and supporting modules. Each layer builds on the previous one, from basic prompt engineering through multi-turn agent conversations with tool use and state management.

The goal is educational: understand how production LLM systems are built, not to deploy a finished product. Each notebook is self-contained but can reference downstream code (e.g., notebook 03 uses the retriever from notebook 02).

**Key constraint**: All inference runs locally on consumer GPU hardware (8GB VRAM, RTX 5070) using Ollama and open-source models. This drives architectural decisions throughout (quantization, efficient retrieval, memory management).

## Project Structure

```text
llm-engineer/
├── notebooks/                      # Progressive learning notebooks
│   ├── 01_prompting.ipynb         # System prompts, temperature, few-shot, CoT
│   ├── 02_rag.ipynb               # Chunking, embeddings, vector retrieval, evaluation
│   ├── 03_agents.ipynb            # ReAct loop, LangGraph agents, tool use
│   └── 04_finetuning.ipynb        # QLoRA fine-tuning on sklearn documentation
│
├── src/rag/                        # Reusable RAG modules
│   ├── ingest.py                  # Scrape sklearn docs → chunked plaintext
│   ├── retriever.py               # ChromaDB + SentenceTransformer retrieval
│   ├── agent_graph.py             # LangGraph agent implementation
│   └── __init__.py
│
├── data/
│   ├── chroma/                    # ChromaDB persistent vector store
│   ├── listas/                    # Rosenbaum's 1000 Essential Films CSV
│   ├── docs/                      # sklearn documentation (plaintext)
│   ├── finetune/                  # Fine-tuning dataset (JSONL)
│   └── finetuned_model/           # QLoRA checkpoints
│
├── requirements.txt               # Python dependencies
└── README.md                       # This file
```

## Notebooks

### 01_prompting.ipynb

**Techniques**: system prompts, temperature control, few-shot learning, chain-of-thought, structured output.

Explores fundamental prompt engineering with direct API calls to Ollama (no RAG, no tools). Uses qwen2.5:7b locally.

**Key experiments**:

- Effect of system prompt framing on response quality
- Temperature sweep (0.0 → 1.0) and output diversity
- Few-shot examples for task specialization
- Chain-of-thought (CoT) for reasoning tasks
- JSON-formatted structured output

**Outcome**: Baseline understanding of how local LLM behavior changes with prompt design.

---

### 02_rag.ipynb

**Techniques**: document chunking (sliding window), semantic embeddings (multilingual SentenceTransformer), ChromaDB indexing, dense retrieval, custom evaluation metrics.

Builds a retrieval layer over sklearn documentation. Data flow: HTML → plaintext chunks → embeddings → vector store → retrieval at query time.

**Data pipeline**:

1. `ingest.py`: Scrape sklearn docs from 5 module pages (cross-validation, ensemble, preprocessing, feature selection, model evaluation) → 45K words in plaintext.
2. Chunking: 300-word sliding window with 100-word overlap → 184 chunks.
3. Embeddings: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (forced to CPU to avoid GPU contention with Ollama).
4. Storage: ChromaDB persistent collection with metadata (source, chunk_id).

**Custom evaluation** (no RAGAS dependency):

- **Faithfulness** (0.937): LLM extracts factual claims from generated answer, verifies each against retrieved context.
- **Answer relevancy** (0.850): Cosine similarity between query embedding and answer embedding.
- **Context precision** (0.125): Fraction of retrieved chunks marked "necessary" by LLM judgment.

**Retrieval benchmark**: k=2 vs k=4 comparison shows diminishing returns; k=4 selected for balance.

**Outcome**: Functional RAG pipeline; custom metrics replace RAGAS 0.4.x API changes.

---

### 03_agents.ipynb

**Techniques**: ReAct loop (manual), LangGraph state machines, tool binding, conversation history, memory.

Two agent implementations accessing both sklearn documentation and Rosenbaum's 1000 Essential Films list:

#### Implementation 1: ReAct agent (manual)

- Explicit loop: think → act → observe → repeat.
- History stored as list of `{"role": "user"/"assistant", "content": str}` dicts.
- All context passed to each LLM invocation.

#### Implementation 2: LangGraph agent (stateful)

- `MessagesState`: automatic message accumulation.
- `ToolNode`: automatic tool invocation without manual parsing.
- Conditional edges: `should_continue()` routes to tool_node if `tool_calls` present, else END.
- Cleaner separation of concerns; easier to extend.

#### Tools (via `@tool` decorator)

- `search_docs(query, k=4)`: sklearn documentation retrieval.
- `compare_algorithms(algo1, algo2, k=3)`: dual-retrieval + side-by-side comparison.
- `search_movies(query)`: filter Rosenbaum list by title/director.
- `get_top_movies(n=10, by="IMDb Rating")`: ranked film list.
- `get_unwatched_recommendations(n=10, min_rating=7.5)`: personalized film picks.
- `search_by_year_range(from_year, to_year)`: temporal film filter.
- `movie_stats(column)`: numeric or categorical summary statistics.

#### Memory

Conversation history implicitly enables multi-turn context. Example:

```text
Q1: "¿Películas de Godard?"
Q2: "¿Y cuántas hay de los 60?"  ← refers to "Godard" from Q1 without restating
```

#### Benchmark (4 diverse queries)

- ReAct: ~2.5s per query, 3–4 tool calls per turn.
- LangGraph: ~1.8s per query, same tool invocation, cleaner code.

**Outcome**: Working multi-tool agent with implicit memory; LangGraph as preferred architecture for production readiness.

---

### 04_finetuning.ipynb

**Techniques**: instruction dataset generation, QLoRA (quantized LoRA), 4-bit NF4 quantization, HuggingFace Transformers + TRL, gradient accumulation, perplexity evaluation.

Fine-tunes Qwen2.5-1.5B on sklearn documentation in instruction format.

**Data pipeline**:

1. Load 184 chunks from ChromaDB.
2. Generate questions: Ollama (qwen2.5:7b, local) generates 2 synthetic questions per chunk → 368 instruction pairs.
3. Format: `{"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": chunk}]}`
4. Save: `data/finetune/sklearn_instruct.jsonl`

**Training setup**:

- Model: `Qwen/Qwen2.5-1.5B-Instruct` (1.5B params, no auth required).
- Quantization: 4-bit NF4 with double quant (`bitsandbytes`).
- LoRA: rank 8, target modules q_proj + v_proj.
- Hardware: RTX 5070 (8GB VRAM) with CPU offloading.
- Batch: 1 instance × 8 gradient accumulation steps = effective batch 8.
- Epochs: 3 with cosine decay, 10 warmup steps.
- Optimizer: `paged_adamw_8bit` (memory efficient).

**Results**:

- **Perplexity**: Base 18.89 → Fine-tuned 16.53 (**12.5% improvement**).
- Checkpoints saved every 25 steps; all 3 epochs complete.
- Inference: Load base model + LoRA adapter, merge or keep separate.

**Outcome**: End-to-end fine-tuning pipeline; demonstrates practical QLoRA on limited hardware.

---

## Tech Stack

| Component | Tool/Library | Purpose |
| --- | --- | --- |
| **LLM Inference** | Ollama | Local model serving (qwen2.5:7b) |
| **LLM (Fine-tuning)** | Qwen 2.5 (1.5B) | Open-weight instruction-tuned model |
| **Embeddings** | sentence-transformers | Multilingual semantic similarity |
| **Vector DB** | ChromaDB | Persistent dense retrieval |
| **LLM Interface** | LangChain | Unified API for local & remote models |
| **Agent Framework** | LangGraph | Stateful agent orchestration |
| **Quantization** | bitsandbytes | 4-bit NF4 quantization |
| **Fine-tuning** | PEFT + TRL | LoRA adapters + supervised fine-tuning trainer |
| **Transformers** | transformers | Model loading, inference, training loops |
| **Data** | HuggingFace Datasets | Instruction dataset handling |
| **Runtime** | Python 3.10 | All notebooks and modules |

---

## Key Results

### Fine-tuning Performance

- **Perplexity improvement**: 12.5% (18.89 → 16.53 on sklearn evaluation texts).
- **Training efficiency**: 1.5B model trained on 8GB GPU using 4-bit quantization + gradient accumulation.
- **Convergence**: 3 epochs, ~200 steps, ~15 minutes on RTX 5070.

### RAG Evaluation

- **Faithfulness**: 0.937 (claims extracted from generated answer verified against retrieved context).
- **Answer relevancy**: 0.850 (query-answer semantic similarity).
- **Context precision**: 0.125 (fraction of retrieved chunks marked necessary; low precision indicates over-retrieval, acceptable trade-off).

### Embeddings

- **Model**: `paraphrase-multilingual-mpnet-base-v2` (768-dim).
- **Coverage**: Handles English (sklearn docs) and Spanish (film queries) in single embedding space.
- **Inference**: 50-100ms per batch on CPU (GPU reserved for LLM).

---

## Setup

### Prerequisites

- **OS**: Linux (tested on Ubuntu 22.04).
- **GPU**: NVIDIA GPU with CUDA 13+ (tested on RTX 5070, 8GB VRAM).
- **Python**: 3.10+.

### Install Ollama

```bash
# Download and install
curl -fsSL https://ollama.ai/install.sh | sh

# Start the server (in background or separate terminal)
ollama serve

# Pull required models
ollama pull qwen2.5:7b           # Main LLM (7.3GB)
ollama pull nomic-embed-text     # Small embedding model (optional)
ollama pull mxbai-embed-large    # Large multilingual embeddings (optional)
```

### Create Virtual Environment

```bash
cd llm-engineer
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Key packages**:

- `langchain` + `langchain-openai`: Unified LLM interface to Ollama.
- `langgraph`: Agent state management.
- `chromadb` + `sentence-transformers`: Vector retrieval.
- `transformers` + `peft` + `trl`: Fine-tuning infrastructure.
- `bitsandbytes`: Quantization backend.
- `jupyter`: Notebook runtime.

### Run Notebooks

```bash
jupyter notebook
```

Navigate to `notebooks/01_prompting.ipynb` and run cells sequentially. Each notebook is self-contained:

- `01_prompting`: Standalone; requires only Ollama.
- `02_rag`: Requires `data/docs/` (from `ingest.py`) and Rosenbaum CSV.
- `03_agents`: Requires RAG pipeline from `02_rag`.
- `04_finetuning`: Requires dataset from ChromaDB; generates fine-tuned checkpoints.

### Verify Setup

```python
# Quick sanity check
from src.rag.retriever import Retriever
r = Retriever()
results = r.retrieve("cross-validation", k=2)
print(f"Retrieved {len(results)} chunks")
```

---

## References

- [Ollama](https://ollama.ai) — Local model serving.
- [LangGraph](https://github.com/langchain-ai/langgraph) — Agent orchestration.
- [PEFT](https://github.com/huggingface/peft) — Parameter-efficient fine-tuning (LoRA).
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) — Quantization.
- [sentence-transformers](https://www.sbert.net/) — Semantic embeddings.
- [ChromaDB](https://docs.trychroma.com/) — Vector storage.

---

**Status**: Learning project. Code is pedagogical, not production-hardened. GPU memory constraints and local inference are intentional constraints driving the design.
