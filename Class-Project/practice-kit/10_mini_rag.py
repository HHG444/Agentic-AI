# %% [markdown]
# # 10 - A complete mini RAG pipeline (2.8 / 2.9, end to end)
# Ingestion:  documents -> chunks -> embeddings -> vector store
# Query time: question -> embed -> retrieve top-k -> enriched prompt -> LLM -> grounded answer
# RAG does not train the model. If the context lacks the answer, the model must say so.

# %%
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.embeddings import cosine, get_embeddings
from common.llm_client import get_completion

# %% 1-2. Load + chunk
text = Path("data/support_notes.txt").read_text(encoding="utf-8")
docs = [Document(page_content=text, metadata={"source": "support_notes.txt"})]
chunks = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=60).split_documents(docs)
print("chunks:", len(chunks))

# %% 3-4. Embed + store. FAISS if installed, otherwise a tiny in-memory store.
emb = get_embeddings()
try:
    from langchain_community.vectorstores import FAISS

    store = FAISS.from_documents(chunks, emb)
    retrieve = lambda q, k=3: store.similarity_search(q, k=k)  # noqa: E731
    print("vector store: FAISS")
except Exception:
    vectors = emb.embed_documents([c.page_content for c in chunks])

    def retrieve(q, k=3):
        qv = emb.embed_query(q)
        ranked = sorted(zip(chunks, vectors), key=lambda cv: cosine(qv, cv[1]), reverse=True)
        return [c for c, _ in ranked[:k]]

    print("vector store: in-memory list (install faiss-cpu for FAISS)")

# %% 5-7. Retrieve -> enrich prompt -> answer
def rag_answer(question: str, k: int = 3) -> str:
    hits = retrieve(question, k)
    context = "\n\n---\n\n".join(h.page_content for h in hits)
    prompt = f"""Answer using ONLY the context below.
If the context is insufficient, say "I don't have that information in the policy."
Cite the section heading you used.

Context:
{context}

Question: {question}"""
    return get_completion(prompt), hits


for q in [
    "Am I eligible for an extended warranty on a keyboard?",
    "My ticket has been open 6 days. Can I escalate?",
    "What is the CEO's phone number?",  # not in the documents -> should refuse
]:
    answer, hits = rag_answer(q)
    print(f"\nQ: {q}\nRetrieved: {[h.page_content.splitlines()[0][:50] for h in hits]}\nA: {answer}")

# %% [markdown]
# **Retrieval vs live lookup:** "What is the warranty policy?" -> RAG over documents.
# "What is MY ticket's status right now?" -> query the ticket database/API (see 12_react_agent).
