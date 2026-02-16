from src.chat.llm_client import LLMClient
from src.chat.prompts import formatting_messages
from src.data.schema import PredictionResult


class ResponseFormatter:
    def __init__(self, llm: LLMClient):
        self._llm = llm

    def format(self, features_used, prediction: PredictionResult, question):
        msgs = formatting_messages(
            features_used=features_used,
            prediction=prediction.model_dump(),
            original_question=question,
        )
        return self._llm.complete(msgs, temperature=0.5, max_tokens=2048)
