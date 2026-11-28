# %% [markdown]
# # 11 - Memory & caching: exact match vs semantic match (Nov 14)
# Save a validated Q&A, reuse it for repeated questions -> faster, fewer LLM calls, fewer tokens.
# A similar question does NOT automatically deserve the same answer: check intent, freshness,
# context and permissions. The threshold below is something you must tune and test.

# %%
import time

from common.embeddings import cosine, get_embeddings
from common.llm_client import get_completion

emb = get_embeddings()


class SemanticCache:
    def __init__(self, threshold: float = 0.80, ttl_seconds: int = 24 * 3600):
        self.items = []  # (question, vector, answer, saved_at, audience)
        self.threshold, self.ttl = threshold, ttl_seconds

    def lookup(self, question: str, audience: str = "public"):
        norm = question.strip().lower()
        now = time.time()
        for q, _, a, t, aud in self.items:  # 1) exact match
            if q.strip().lower() == norm and aud == audience and now - t < self.ttl:
                return a, "exact", 1.0
        qv = emb.embed_query(question)  # 2) semantic match
        best = max(((cosine(qv, v), a, t, aud) for _, v, a, t, aud in self.items),
                   default=(0, None, 0, None), key=lambda x: x[0])
        score, a, t, aud = best
        if a and score >= self.threshold and aud == audience and now - t < self.ttl:
            return a, "semantic", score
        return None, "miss", score

    def save(self, question, answer, audience="public"):
        self.items.append((question, emb.embed_query(question), answer, time.time(), audience))


cache = SemanticCache()


def answer(question: str, audience: str = "public") -> str:
    cached, kind, score = cache.lookup(question, audience)
    if cached:
        print(f"  [cache {kind} hit, score={score:.2f}]")
        return cached
    print(f"  [cache miss, best score={score:.2f}] -> calling LLM")
    out = get_completion(f"Answer briefly for a general audience: {question}")
    cache.save(question, out, audience)  # in production: save only VALIDATED answers
    return out


for q in ["What causes migraines?", "What causes migraines?", "How do migraines happen?",
          "What is my migraine prescription dose?"]:
    print(f"\nQ: {q}")
    print("A:", answer(q)[:200])
