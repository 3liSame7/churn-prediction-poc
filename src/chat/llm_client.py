from groq import Groq
from src.config import GROQ_API_KEY, GROQ_MODEL


def strip_think_tags(text):
    """Remove <think>...</think> blocks from model output."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    if "<think>" in text:
        before = text.split("<think>", 1)[0].strip()
        return before
    return text.strip()


class LLMClient:
    """Thin wrapper around the Groq SDK."""

    def __init__(self, api_key=None, model=None):
        self._client = Groq(api_key=api_key or GROQ_API_KEY)
        self._model = model or GROQ_MODEL

    def complete(self, messages, temperature=0.1, max_tokens=1024):
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""
        return strip_think_tags(text)

    @property
    def model_name(self):
        return self._model
