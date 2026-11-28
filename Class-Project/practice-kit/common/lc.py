"""LangChain chat model matching the backend chosen in common/llm_client.py."""
from __future__ import annotations

import os

from common.llm_client import BACKEND, MODEL, get_chat_completion


def get_lc_llm():
    if BACKEND == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            api_key=os.environ["API_KEY"],
            api_version=os.environ["AZURE_API_VERSION"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            azure_deployment=MODEL,
        )
    if BACKEND in ("lms", "openai"):
        from langchain_openai import ChatOpenAI

        kw = {"model": MODEL}
        if os.getenv("OPENAI_BASE_URL"):
            kw["base_url"] = os.environ["OPENAI_BASE_URL"]
        return ChatOpenAI(**kw)

    # mock: a Runnable that accepts a prompt value / messages and returns an AIMessage
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    def _call(prompt_value):
        msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
        if isinstance(msgs, str):
            msgs = [{"role": "user", "content": msgs}]
        else:
            msgs = [{"role": "user", "content": m.content} for m in msgs]
        return AIMessage(content=get_chat_completion(msgs))

    return RunnableLambda(_call)
