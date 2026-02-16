from dataclasses import dataclass
from typing import Optional

from src.chat.llm_client import LLMClient
from src.chat.feature_extractor import FeatureExtractor
from src.chat.response_formatter import ResponseFormatter
from src.chat.prompts import intent_messages
from src.ml.predictor import ChurnPredictor


@dataclass
class ChatResponse:
    message: str
    session_id: str
    features_extracted: Optional[dict] = None
    prediction: Optional[dict] = None
    intent: str = "prediction"


class ChatPipeline:
    """Main orchestrator. Routes user messages to either
    the prediction pipeline or the analytics agent."""

    def __init__(self, llm: LLMClient, predictor: ChurnPredictor,
                 analytics_agent=None):
        self._llm = llm
        self._extractor = FeatureExtractor(llm)
        self._formatter = ResponseFormatter(llm)
        self._predictor = predictor
        self._analytics = analytics_agent

    def handle(self, user_message, session_id: str):
        intent = self._classify_intent(user_message)

        if intent == "analytics" and self._analytics is not None:
            return self._handle_analytics(user_message, session_id)
        else:
            return self._handle_prediction(user_message, session_id)

    def _classify_intent(self, message):
        msgs = intent_messages(message)
        raw = self._llm.complete(msgs, temperature=0.0, max_tokens=20)
        cleaned = raw.strip().lower()
        if "analytics" in cleaned:
            return "analytics"
        return "prediction"

    def _handle_prediction(self, message, session_id):
        try:
            features = self._extractor.extract(message)
            result = self._predictor.predict(features)

            extracted = features.model_dump(exclude_defaults=True)
            response_text = self._formatter.format(
                features_used=extracted,
                prediction=result,
                question=message,
            )

            return ChatResponse(
                message=response_text,
                session_id=session_id,
                features_extracted=features.model_dump(),
                prediction=result.model_dump(),
                intent="prediction",
            )

        except ValueError as e:
            err = str(e)
            if "not_a_churn_query" in err:
                fallback = (
                    "I'm here to help you assess churn risk for your customers. "
                    "Try describing a customer profile, for example: "
                    "'Fiber optic customer, month-to-month contract, paying $90/month, no tech support'"
                )
            else:
                fallback = (
                    "I couldn't extract customer details from that. "
                    "Could you rephrase with specific attributes like contract type, tenure, services, or monthly charges?"
                )

            return ChatResponse(
                message=fallback,
                session_id=session_id,
                intent="prediction",
            )

    def _handle_analytics(self, message, session_id):
        try:
            answer = self._analytics.query(message)
            return ChatResponse(
                message=answer,
                session_id=session_id,
                intent="analytics",
            )
        except Exception:
            fallback = (
                "Sorry, I couldn't run that analysis right now. "
                "Try rephrasing your question, e.g. 'What is the churn rate by contract type?' "
                "or 'Which internet service has the highest retention?'"
            )
            return ChatResponse(
                message=fallback,
                session_id=session_id,
                intent="analytics",
            )
