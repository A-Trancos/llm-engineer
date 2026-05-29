# llm-engineer

Portfolio project covering LLM engineering: prompting, RAG, agents and evaluation.

## Structure

- `notebooks/` — exploratory notebooks
- `src/rag/` — RAG pipeline modules
- `data/docs/` — source documents for retrieval
- `evals/` — evaluation scripts and results

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add your API key to `.env`:
```
ANTHROPIC_API_KEY=your-key-here
```
