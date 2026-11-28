# Agentic AI class – practice kit

Runnable versions of everything taught Nov 14 – Nov 22 (Ajay's Agentic AI / prompt engineering / RAG sessions).
Every exercise comes as both a `.py` script and a `.ipynb` notebook with the same content.

| # | File | Class topic |
|---|------|-------------|
| 01 | setup_check | Kernel / packages / first model call (LMS steps 7-8) |
| 02 | zero_shot_prompting | 4 prompt elements, prompt structures, wording changes the task |
| 03 | few_shot_prompting | One/few-shot, email subject lines, misleading examples |
| 04 | reasoning_techniques | Step-by-step, self-consistency voting, tree-of-thoughts |
| 05 | conversation_memory_detective | Stateless calls vs message history |
| 06 | manual_chaining | Python-only chaining, check + bounded retry |
| 07 | langchain_runnables_support_bot | "Max" bot: RunnableParallel / Passthrough / Lambda |
| 08 | loaders_and_chunking | TextLoader, CSVLoader, chunk_size / overlap |
| 09 | embeddings_and_similarity | MiniLM 384-d, cosine/Euclidean, the `embed_documents(text)` bug |
| 10 | mini_rag | Full RAG: chunk → embed → FAISS → retrieve → grounded answer |
| 11 | memory_and_semantic_cache | Exact vs semantic cache, migraine example |
| 12 | react_agent_healthcare | Planner → tools → observe → human approval (ReAct) |
| 13 | reflection_and_evaluation | Rubric scoring, revise loop, reference check |

## Quick start

**LMS lab**
```bash
python3 -m venv myenv && source myenv/bin/activate
python -m pip install ipykernel
python -m ipykernel install --user --name myenv --display-name "Python (myenv)"
python -m pip install -r requirements.txt          # class requirements first, then this kit's
cp .env.example .env                               # set LLM_BACKEND=lms
```
Open a notebook → Kernel → Change Kernel → **Python (myenv)** → Run All.

**Windows (local)**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
copy .env.example .env
python -m jupyterlab
```

**No key yet?** Leave `LLM_BACKEND=mock`. Every script runs offline with canned answers, so you can
learn the flow and the code. Switch to `lms`, `openai` or `azure` when you have access.

Run scripts from this folder (`python 10_mini_rag.py`) so `common/` and `data/` are found.

## Files
- `common/llm_client.py` – one connection helper (LMS / OpenAI / Azure / mock), `get_completion`, `get_chat_completion`
- `common/lc.py` – matching LangChain chat model
- `common/embeddings.py` – MiniLM loader with an offline fallback
- `data/` – fictional support policy, ticket CSV, `boarding details.png` (from the class repo's `3-Datasets`)

Never commit `.env`. It is already in `.gitignore`.
