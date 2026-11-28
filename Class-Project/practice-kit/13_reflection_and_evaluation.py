# %% [markdown]
# # 13 - Reflection & output evaluation (Nov 14 / Nov 15)
# Generate -> evaluate against the question + sources -> revise -> check again.
# A model's self-score is NOT proof of correctness. Keep a human / reference check for anything important.

# %%
import json
import re

from common.llm_client import get_completion

SOURCE = ("Refunds are possible within 30 days of purchase if the product is returned in original "
          "packaging.")
QUESTION = "Can I get a refund 45 days after buying my printer?"
RUBRIC = ["relevance", "accuracy", "completeness", "clarity", "usefulness"]


def evaluate(answer: str) -> dict:
    out = get_completion(f"""Score the ANSWER against the QUESTION and SOURCE, 1-5 for each of
{RUBRIC}, and list weaknesses. Return JSON only with those keys plus "weaknesses" and "score".

SOURCE: {SOURCE}
QUESTION: {QUESTION}
ANSWER: {answer}""")
    m = re.search(r"\{.*\}", out, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {"weaknesses": "evaluator returned invalid JSON"}


draft = get_completion(f"Using only this source: {SOURCE}\nAnswer: {QUESTION}")
for round_ in range(1, 3):  # bounded reflection loop
    report = evaluate(draft)
    scores = [report.get(k, 0) for k in RUBRIC if isinstance(report.get(k), (int, float))]
    print(f"round {round_}: scores={scores} weaknesses={report.get('weaknesses')}")
    if scores and min(scores) >= 4:
        break
    draft = get_completion(f"Revise the answer to fix these weaknesses: {report.get('weaknesses')}\n"
                           f"Source: {SOURCE}\nQuestion: {QUESTION}\nPrevious answer: {draft}")
print("\nFinal answer:", draft)

# %% Deterministic check you control (the 'reference' test): 45 > 30 so the answer must say no.
print("Mentions the 30-day limit:", "30" in draft)
