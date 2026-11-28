# %% [markdown]
# # 12 - From plan to ACTION: a ReAct agent with tools + human-in-the-loop (Nov 14 healthcare demo)
# Plain LLM: question -> answer.  Planner: question -> task list (still no action!).
# Agent: goal -> decide -> call tool -> observe -> decide again -> finish / retry / ask a human.
# Tools are ordinary Python functions - they do not call an LLM.
# Booking changes records, so it PAUSES for human approval. Loop has a hard step limit.

# %%
import json
import re

from common.llm_client import BACKEND, get_chat_completion

# %% Fake hospital system (stand-in for a real database / API)
PATIENTS = {"P-01": {"name": "Max Mustermann", "history": ["migraine (2024)", "no known allergies"]}}
SLOTS = {"neurology": ["2026-12-02 10:00", "2026-12-03 15:30"], "general": ["2026-12-01 09:00"]}
BOOKINGS = []


def search_patient(name: str) -> str:
    hits = [pid for pid, p in PATIENTS.items() if name.lower() in p["name"].lower()]
    return json.dumps({"matches": hits})


def get_patient_history(patient_id: str) -> str:
    p = PATIENTS.get(patient_id)
    return json.dumps(p["history"] if p else {"error": "unknown patient"})


def find_slots(specialty: str) -> str:
    return json.dumps({"specialty": specialty, "slots": SLOTS.get(specialty.lower(), [])})


def book_appointment(patient_id: str, slot: str, approve=input) -> str:
    """Consequential action -> human-in-the-loop."""
    ok = approve(f"\n  APPROVAL NEEDED: book {slot} for {patient_id}? [y/N] ").strip().lower() == "y"
    if not ok:
        return json.dumps({"status": "not booked - human declined"})
    BOOKINGS.append((patient_id, slot))
    return json.dumps({"status": "booked", "patient_id": patient_id, "slot": slot})


TOOLS = {f.__name__: f for f in (search_patient, get_patient_history, find_slots, book_appointment)}

SYSTEM = """You are a healthcare front-desk agent. You can call tools.
Tools:
- search_patient(name)
- get_patient_history(patient_id)
- find_slots(specialty)   specialty in: neurology, general
- book_appointment(patient_id, slot)
Rules: do not call tools you do not need. General health questions -> answer directly with a
'not medical advice, see a clinician' note. Never invent patient data.
Reply with ONE JSON object only, no other text:
{"thought": "...", "action": "<tool name or final>", "args": {...}, "answer": "<only when action=final>"}"""


# %% Offline policy so the loop is testable without a model (mimics what a good LLM would decide)
def mock_policy(goal: str, observations: list) -> dict:
    g = goal.lower()
    seen = {o["action"]: o["result"] for o in observations}
    if "book" not in g and "appointment" not in g:
        return {"thought": "general question", "action": "final",
                "answer": "[general info] Migraines are recurrent headaches... (not medical advice)"}
    if "search_patient" not in seen:
        return {"thought": "need patient id", "action": "search_patient", "args": {"name": "Max"}}
    pid = json.loads(seen["search_patient"])["matches"][0]
    if "find_slots" not in seen:
        return {"thought": "need free slots", "action": "find_slots", "args": {"specialty": "neurology"}}
    if "book_appointment" not in seen:
        slot = json.loads(seen["find_slots"])["slots"][0]
        return {"thought": "book first slot", "action": "book_appointment",
                "args": {"patient_id": pid, "slot": slot}}
    return {"thought": "done", "action": "final", "answer": f"Result: {seen['book_appointment']}"}


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {"action": "final", "answer": text}


# %% The ReAct loop: Reason -> Act -> Observe -> repeat
def run_agent(goal: str, max_steps: int = 6, approve=input) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": goal}]
    observations = []
    for step in range(1, max_steps + 1):
        if BACKEND == "mock":
            decision = mock_policy(goal, observations)
        else:
            decision = parse_json(get_chat_completion(messages))
        action = decision.get("action")
        print(f"step {step} | thought: {decision.get('thought')} | action: {action} {decision.get('args', '')}")
        if action == "final":
            return decision.get("answer", "")
        if action not in TOOLS:
            observation = json.dumps({"error": f"unknown tool {action}"})
        else:
            args = decision.get("args", {})
            try:
                observation = (TOOLS[action](**args, approve=approve) if action == "book_appointment"
                               else TOOLS[action](**args))
            except TypeError as e:  # bad arguments -> tell the model, let it retry
                observation = json.dumps({"error": str(e)})
        print(f"        observation: {observation}")
        observations.append({"action": action, "result": observation})
        messages += [{"role": "assistant", "content": json.dumps(decision)},
                     {"role": "user", "content": f"Observation: {observation}"}]
    return "Stopped: step limit reached - escalate to a human."


# %%
print(run_agent("What causes migraines?"))
# auto-approve here so the script runs unattended; in class, remove approve=... to type y/N yourself
print(run_agent("Please book a neurology appointment for Max.", approve=lambda _: "y"))
print("Bookings in system:", BOOKINGS)
