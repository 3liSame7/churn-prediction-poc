import json
import re

from src.chat.llm_client import LLMClient
from src.chat.prompts import extraction_messages
from src.data.schema import CustomerFeatures


class FeatureExtractor:
    """Extracts structured CustomerFeatures from a free-text message via the LLM."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    def extract(self, message):
        msgs = extraction_messages(message)
        raw = self._llm.complete(msgs, temperature=0.1)

        data = self._parse_json(raw)

        if "error" in data:
            raise ValueError(data["error"])

        return CustomerFeatures(**data)

    def _parse_json(self, text):
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())

        raise ValueError(f"Could not parse LLM output as JSON: {text[:200]}")
