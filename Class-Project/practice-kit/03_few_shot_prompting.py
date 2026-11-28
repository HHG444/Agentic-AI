# %% [markdown]
# # 03 - One-shot & few-shot prompting (Demo_02 / 0.1.5)
# Examples live in the prompt (context). They do NOT retrain the model - that would be fine-tuning.

# %%
from common.llm_client import get_completion

review = "The delivery was late, but the support agent fixed everything quickly."

zero = f"Classify the review as positive, negative or mixed. Return only the label.\n\nReview: {review}"

few = f"""Classify each review as positive, negative or mixed. Return only the label.

Review: "Your customer support was helpful, very satisfied."
Label: positive

Review: "The app crashes every time I open it."
Label: negative

Review: "Great price, but the battery dies fast."
Label: mixed

Review: "{review}"
Label:"""

print("Zero-shot:", get_completion(zero))
print("Few-shot :", get_completion(few))

# %% Email subject-line exercise: pattern from examples + explicit constraints
subject_prompt = """Write a subject line for the last email, following the style of the examples.
Constraints: max 8 words, neutral tone, do not invent details that are not in the email.

Email: Hi team, the Q3 review is moved from Monday to Wednesday 10am.
Subject: Q3 review moved to Wednesday 10am

Email: Reminder - submit expense reports by Friday so finance can close the month.
Subject: Expense reports due Friday

Email: Hi all, tomorrow's standup is cancelled; post your updates in the channel instead.
Subject:"""
print(get_completion(subject_prompt))

# %% Caution: WRONG examples mislead the model. Try it and compare.
misleading = """Country: France -> Capital: Paris
Country: Japan -> Capital: Osaka
Country: Italy -> Capital: Rome
Country: Australia -> Capital:"""
print(get_completion(misleading))
