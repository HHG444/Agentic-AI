# %% [markdown]
# # 07 - LangChain runnables: the "Max" customer-support bot (Nov 22, 2.1 / 2.2)
# prompt | llm | parser  =  RunnableSequence
# RunnableParallel runs independent branches on the same input; RunnablePassthrough.assign adds keys.
# A fixed chain is still a WORKFLOW, not an agent - it never chooses its own next action.

# %%
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from common.lc import get_lc_llm

llm = get_lc_llm()
parser = StrOutputParser()

# %% Three independent analysis prompts
language_prompt = ChatPromptTemplate.from_template(
    "Identify the language of this customer message. Return only the language name.\n\n{input}")
intent_prompt = ChatPromptTemplate.from_template(
    "Classify the customer's intent. Choose one: greeting, ticket_status, complaint, escalation, other. "
    "Return only the label.\n\n{input}")
sentiment_prompt = ChatPromptTemplate.from_template(
    "Classify the sentiment as positive, neutral, or negative. Return only the label.\n\n{input}")

language_chain = language_prompt | llm | parser
intent_chain = intent_prompt | llm | parser
sentiment_chain = sentiment_prompt | llm | parser

# %% Parallel analysis, keeping the original input alongside the results
analysis = RunnableParallel(
    input=RunnableLambda(lambda d: d["input"]),
    language=language_chain,
    intent=intent_chain,
    sentiment=sentiment_chain,
)

response_prompt = ChatPromptTemplate.from_template("""You are a customer-support assistant.
Customer message: {input}
Detected language: {language}
Customer intent: {intent}
Customer sentiment: {sentiment}

Respond in the customer's language. If the customer is unhappy, acknowledge it first.
Ask for missing information (e.g. ticket number). Do NOT claim you checked a ticket or created an
escalation - you have no access to a ticketing system. Never try to upsell an unhappy customer.""")

chatbot = analysis | RunnablePassthrough.assign(response=response_prompt | llm | parser)

# %% Try the class conversation
for msg in [
    "Hi, I am Max.",
    "I am contacting to inquire about my ticket status.",
    "Ich habe eine Frage zu meinem Ticket.",
    "I am not happy with your service. My ticket is still unresolved, and I want to escalate.",
]:
    r = chatbot.invoke({"input": msg})
    print(f"\n> {msg}\n  language={r['language']} | intent={r['intent']} | sentiment={r['sentiment']}")
    print("  reply:", r["response"][:300])

# %% Sequential chain with the wiring fix: reshape output to match the next prompt's variable
answer_prompt = ChatPromptTemplate.from_template("Answer this question briefly:\n{input}")
translate_prompt = ChatPromptTemplate.from_template(
    "Translate the following text into German. Return only the translation:\n\n{text}")
sequential = (answer_prompt | llm | parser
              | RunnableLambda(lambda a: {"text": a})
              | translate_prompt | llm | parser)
print(sequential.invoke({"input": "What is cryptocurrency?"}))
