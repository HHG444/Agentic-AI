"""
One place to connect to a model, so every exercise script stays short.

Backends (pick with LLM_BACKEND in your .env):
  lms    -> OpenAI() with no arguments. The LMS lab injects the key/base URL for you.
  openai -> OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)
  azure  -> AzureOpenAI using the SAME variable names as Ajay's repo .env:
            API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_API_VERSION, AZURE_DEPLOYMENT_NAME
  mock   -> no network, canned answers. Lets you test the *flow* of any script offline.

If LLM_BACKEND is not set, we guess: azure vars -> azure, OPENAI vars -> openai, else mock.
"""
from __future__ import annotations

import os
import re

try:
    from dotenv import load_dotenv

    load_dotenv()  # reads .env in the current folder if present
except ImportError:  # python-dotenv is optional
    pass


def _guess_backend() -> str:
    if os.getenv("LLM_BACKEND"):
        return os.getenv("LLM_BACKEND").lower()
    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("API_KEY"):
        return "azure"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "mock"


BACKEND = _guess_backend()
MODEL = (
    os.getenv("AZURE_DEPLOYMENT_NAME")  # Azure: the *deployment* name, not the raw model name
    or os.getenv("OPENAI_MODEL")
    or "gpt-5-mini"  # the model used in the LMS demo
)


# --------------------------------------------------------------------------- mock
class _MockClient:
    """Tiny stand-in that mimics client.chat.completions.create(...).choices[0].message.content"""

    class _Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def __init__(self):
        self.chat = self._Obj(completions=self._Obj(create=self._create))
        self.embeddings = self._Obj(create=self._embed)

    @staticmethod
    def _answer(messages) -> str:
        last = messages[-1]["content"] if messages else ""
        low = last.lower()
        if "return only one label" in low or "return only the label" in low:
            if any(w in low for w in ("not happy", "unhappy", "escalate", "terrible", "angry")):
                return "negative" if "sentiment" in low else "escalation"
            if "sentiment" in low:
                return "neutral"
            return "other"
        if "language" in low and "return only" in low:
            return "German" if re.search(r"\b(ich|habe|eine|frage)\b", low) else "English"
        if "subject" in low:
            return "Meeting moved to Thursday"
        if "json" in low and "score" in low:
            return '{"relevance": 4, "accuracy": 4, "completeness": 3, "clarity": 5, "usefulness": 4, "weaknesses": "mock review"}'
        if "translate" in low:
            return "[mock German translation]"
        return f"[mock answer to: {last[:70]!r}]"

    def _create(self, model=None, messages=None, **_):
        text = self._answer(messages or [])
        msg = self._Obj(content=text, role="assistant", tool_calls=None)
        return self._Obj(choices=[self._Obj(message=msg, finish_reason="stop")])

    def _embed(self, model=None, input=None, **_):
        from common.embeddings import HashingEmbeddings

        items = [input] if isinstance(input, str) else list(input)
        vecs = HashingEmbeddings(dim=1536).embed_documents(items)
        return self._Obj(data=[self._Obj(embedding=v, index=i) for i, v in enumerate(vecs)])


# --------------------------------------------------------------------------- factory
def get_client():
    """Return a client exposing .chat.completions.create(...) for the chosen backend."""
    if BACKEND == "mock":
        return _MockClient()

    if BACKEND == "azure":
        from openai import AzureOpenAI

        return AzureOpenAI(
            api_key=os.environ["API_KEY"],
            api_version=os.environ["AZURE_API_VERSION"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        )

    from openai import OpenAI

    if BACKEND == "lms":
        return OpenAI()  # lab injects credentials
    return OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=os.environ["OPENAI_API_KEY"],
    )


client = get_client()


def get_chat_completion(messages, model: str = MODEL, **settings) -> str:
    """Send a FULL message list (system/user/assistant) and return just the text.

    Generation settings (temperature, top_p, max_completion_tokens, ...) are passed
    through only if you give them. Some models (e.g. gpt-5-mini) reject temperature -
    add optional settings one at a time, as Ajay recommended.
    """
    # Newer models/APIs use max_completion_tokens; older Azure API versions use max_tokens.
    # Set MAX_TOKENS_PARAM=max_tokens in .env if you get "unrecognized argument".
    token_param = os.getenv("MAX_TOKENS_PARAM", "max_completion_tokens")
    if "max_tokens" not in settings and "max_completion_tokens" not in settings:
        settings[token_param] = 1500
    response = client.chat.completions.create(model=model, messages=messages, **settings)
    content = response.choices[0].message.content
    if not content:
        return f"[No content | finish_reason={response.choices[0].finish_reason}]"
    return content.strip()


def get_completion(prompt: str, model: str = MODEL, **settings) -> str:
    """Stateless helper used in class: one user message in, text out. No memory."""
    return get_chat_completion([{"role": "user", "content": prompt}], model=model, **settings)


def describe() -> str:
    return f"backend={BACKEND} model={MODEL}"
