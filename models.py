"""
models - One place that decides which model we talk to

Every lab imports get_model() from here, so no lab hard-codes a provider.

  GROQ_API_KEY in .env      ->  Groq answers
  GROQ_API_KEY left empty   ->  DeepSeek answers (needs DEEPSEEK_API_KEY)

To switch provider you only edit .env. You do not touch any code.
To change the model, edit the two names below.

You do not run this file. The labs import it.
"""

import os

from dotenv import load_dotenv

# override=True: the .env file in this folder always wins over keys saved in Windows settings.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

GROQ_MODEL = "openai/gpt-oss-120b"      # an open model, hosted by Groq
DEEPSEEK_MODEL = "deepseek-chat"


_LAST_SECRETS_ERROR = ""


def _get_secret(name: str) -> str:
    """Read a key from environment/.env first, then Streamlit secrets (top-level or nested)."""
    global _LAST_SECRETS_ERROR
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        _LAST_SECRETS_ERROR = ""
        if name in st.secrets:
            return str(st.secrets[name]).strip()
        # Also check one level of nested TOML tables (e.g. [secrets] or [api])
        for section in st.secrets.values():
            if isinstance(section, dict) and name in section:
                return str(section[name]).strip()
    except Exception as exc:
        msg = str(exc)
        if "No secrets found" not in msg:
            _LAST_SECRETS_ERROR = msg
    return ""


def secrets_error() -> str:
    """Return any TOML/secrets parsing error encountered when reading st.secrets."""
    return _LAST_SECRETS_ERROR


def groq_key():
    return _get_secret("GROQ_API_KEY")


def deepseek_key():
    return _get_secret("DEEPSEEK_API_KEY")


def which_provider():
    """Return the name of the provider we will actually use."""
    if groq_key() != "":
        return "Groq"
    if deepseek_key() != "":
        return "DeepSeek"
    return "none"


def get_model(temperature=0.0, max_tokens=500):
    """Return a chat model. Groq if we have its key, otherwise DeepSeek."""
    provider = which_provider()
    if provider == "Groq":
        from langchain_groq import ChatGroq
        # This model thinks before it answers, and the thinking counts towards max_tokens.
        # So we keep the thinking short and leave extra room, or the answer can come back empty.
        return ChatGroq(model=GROQ_MODEL, api_key=groq_key(), temperature=temperature,
                        max_tokens=max_tokens + 700, reasoning_effort="low", max_retries=4)
    if provider == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(model=DEEPSEEK_MODEL, api_key=deepseek_key(),
                            temperature=temperature, max_tokens=max_tokens)
    print("No model key found. Put GROQ_API_KEY in the .env file, then run 00_setup_check.py.")
    raise SystemExit()
