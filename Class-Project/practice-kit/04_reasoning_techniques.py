# %% [markdown]
# # 04 - Reasoning prompts: structured steps, self-consistency, tree-of-thoughts (Demo_03)
# A written explanation helps you CHECK an answer; it is not a guaranteed record of the model's
# internal reasoning. Always verify the arithmetic yourself.

# %%
import re
from collections import Counter

from common.llm_client import get_completion

# %% Structured step-by-step prompt
math_q = ("Maria has 8 markers and buys two packs of four markers. How many markers does she have? "
          "Show the key calculation, then give 'Final answer: <number>'.")
print(get_completion(math_q))
print("Check in Python:", 8 + 2 * 4)

# %% Self-consistency: ask several times, majority-vote the final answers.
# One API call does NOT do this for you - your code has to loop and vote.
q = ("Emily has 4 notebooks and buys five packs of two notebooks. How many notebooks now? "
     "Finish with 'Final answer: <number>'.")
answers = []
for _ in range(5):
    out = get_completion(q)
    m = re.search(r"final answer:\s*(-?\d+)", out, re.I)
    answers.append(m.group(1) if m else "unparsed")
print("Votes:", Counter(answers), "| expected:", 4 + 5 * 2)

# %% Tree-of-thoughts style: branch, score, prune, decide
tot = """Goal: travel from Bengaluru to Mysuru tomorrow morning.
Constraints: budget under 1500 INR, arrive before 11:00.
1. List 3 alternative options (branches).
2. Score each on cost, travel time and comfort (1-5).
3. Discard options that break a constraint and say why.
4. Recommend one option and list remaining uncertainties."""
print(get_completion(tot))

# %% Step-by-step instruction prompt from 0.1.6 (sentiment with weighted aspects)
print(get_completion("""Analyze the sentiment of the review step by step:
1. Identify the positive aspect and score it out of 10.
2. Identify the negative aspect and score it out of 10.
3. Weigh them to determine overall sentiment.
4. Give the final label with justification.
Review: "The product is very well designed but shipping took three weeks." """))
