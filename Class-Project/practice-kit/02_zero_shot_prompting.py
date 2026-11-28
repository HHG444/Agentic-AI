# %% [markdown]
# # 02 - Zero-shot prompting (Demo_01 / 0.1.4)
# Zero-shot = instructions, no examples. Watch how adding the 4 prompt elements changes output:
# Instruction - Context - Input data - Output requirement.

# %%
from common.llm_client import get_completion

# %% Prompt structures Ajay compared: question only -> instruction -> instruction + labels + format
variants = {
    "1. input only":            "I think the holidays are okay.",
    "2. vague instruction":     "Classify: I think the holidays are okay.",
    "3. task + labels + format": (
        "Classify the sentiment as positive, neutral, or negative.\n"
        "Return only one label.\n\n"
        "Text: I think the holidays are okay."
    ),
}
for name, prompt in variants.items():
    print(f"--- {name}\n{get_completion(prompt)}\n")

# %% Same topic, clearer audience + output requirement
print(get_completion("Explain artificial intelligence in simple terms."))
print("\n=== with audience + format ===")
print(get_completion("Explain artificial intelligence to a beginner in three bullet points."))

# %% A full 4-element prompt (from the Nov 14 notes)
itinerary = """Instruction: Create a day-by-day itinerary.
Context: A solo traveler who enjoys traditional arts and cultural activities.
Input data: Visiting Japan from April 1-14.
Output requirement: A markdown table with columns Day | City | Activities | Free time. Max 14 rows."""
print(get_completion(itinerary))

# %% Wording changes the task (Nov 15): completion vs pattern vs explicit task
print(get_completion("It is July and it is"))
print(get_completion("December: it is cold.\nJuly: it is"))
print(get_completion("We spent July on the beach and loved every minute. Describe the sentiment."))
