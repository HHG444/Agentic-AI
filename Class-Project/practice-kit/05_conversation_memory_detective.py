# %% [markdown]
# # 05 - Conversation history: the detective example (0.1.6)
# Lesson: separate API calls share NO memory. Your app must send the history every time.

# %%
from common.llm_client import get_chat_completion, get_completion

prompts = [
    "Start the investigation at a museum.",
    "Describe the crime scene and three clues.",
    "Describe an unusual object found there.",
    "Explain how the object could relate to the crime.",
    "Identify a plausible suspect and state what remains uncertain.",
]

# %% WITHOUT history - every call is a brand-new conversation (location/object drift)
for p in prompts:
    print(f"Prompt: {p}\nResponse: {get_completion(p)[:400]}\n")

# %% WITH history - pass the growing message list (a list of dicts)
messages = [{
    "role": "system",
    "content": ("You are a detective. Keep the location, evidence and characters consistent. "
                "For each step use the format:\nObservation:\nReasoning:\nConclusion:"),
}]
for p in prompts:
    messages.append({"role": "user", "content": p})
    answer = get_chat_completion(messages)
    messages.append({"role": "assistant", "content": answer})
    print(f"Prompt: {p}\nResponse: {answer[:600]}\n")

print("Messages now in history:", len(messages))

# %% Common bug from class: passing the list into the STRING helper
# get_completion(messages)  -> wraps the whole list as the content of one user message. Wrong.
# Use get_chat_completion(messages) for history.

# %% Keep history bounded (long chats cost tokens). Keep system + last N turns.
def trim_history(msgs, keep_last=6):
    return msgs[:1] + msgs[1:][-keep_last:]

print(len(trim_history(messages)))
