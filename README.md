# Modular RAG + Tool-Calling AI Agent (Python)

A clean, modular Python AI Agent that combines a **Retrieval-Augmented Generation (RAG)** pipeline with explicit **tool-calling workflows**, structured output formatting, and automated edge-case evaluation.

## Architecture
1. **Input Handling (`agent.py`):** Validates and sanitizes incoming queries before invoking the LLM.
2. **RAG Pipeline (`rag_engine.py`):** Loads `.txt` / `.pdf` technical manuals, splits text into overlapping chunks, generates vector embeddings, and performs cosine-similarity retrieval with a minimum confidence threshold to prevent hallucinations.
3. **Tool Execution (`tools.py`):** Exposes grounded Python functions (`search_knowledge_base`, `calculate_battery_backup`) with structured JSON return payloads and error handling.
4. **Explicit Agent Loop (`agent.py`):** Traces every tool call step-by-step (`max_steps` guarded) and formats responses cleanly.
5. **Evaluation Harness (`eval_tests.py`):** Tests single-step RAG, tool math, multi-step reasoning, out-of-scope hallucination resistance, and empty-input edge cases.

## Quick Start
```bash
git clone https://github.com/asuser11/rag-agent-workflow.git
cd rag-agent-workflow
python -m venv venv
# Windows:
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the root directory (or copy `.env.example`):
```text
GEMINI_API_KEY=your_api_key_here
```

Run the interactive agent:
```bash
python agent.py
```

Run the automated test suite:
```bash
python eval_tests.py
```
