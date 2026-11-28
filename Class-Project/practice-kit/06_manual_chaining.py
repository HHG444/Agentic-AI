# %% [markdown]
# # 06 - Manual chaining with plain Python (Nov 22)
# User input -> function -> LLM -> output -> next function. No framework needed.
# Different steps may use different models; pass each step the context it needs.

# %%
from common.llm_client import MODEL, get_completion


def get_translation(text: str, target_language: str, model: str = MODEL) -> str:
    return get_completion(
        f"Translate the following text into {target_language}. Return only the translation.\n\n{text}",
        model=model,
    )


def classify(text: str, task: str, labels: list[str]) -> str:
    return get_completion(
        f"{task} Choose one of: {', '.join(labels)}. Return only the label.\n\n{text}"
    ).strip().lower()


# %% Sequential: answer -> translate
answer = get_completion("Explain cryptocurrency in three simple sentences.")
print("Original:\n", answer)
print("\nGerman:\n", get_translation(answer, "German"))

# %% A small support pipeline with a CHECK + RETRY loop (bounded!)
message = "I am not happy with your service. My ticket is still unresolved and I want to escalate."
intent = classify(message, "Classify the customer's intent.",
                  ["greeting", "ticket_status", "complaint", "escalation", "other"])
sentiment = classify(message, "Classify the sentiment.", ["positive", "neutral", "negative"])
print("intent:", intent, "| sentiment:", sentiment)

MAX_TRIES = 3
for attempt in range(1, MAX_TRIES + 1):
    reply = get_completion(
        f"You are a support assistant. Customer intent: {intent}. Sentiment: {sentiment}.\n"
        "Acknowledge frustration if negative, ask for the ticket number, and do NOT claim you "
        "checked any system (you have no ticket access). Max 80 words.\n\n"
        f"Customer: {message}"
    )
    ok = len(reply.split()) <= 90 and "checked your ticket" not in reply.lower()
    print(f"attempt {attempt}: passed={ok}")
    if ok:
        break
print(reply)
