from functools import lru_cache

from src.ml.predictor import ChurnPredictor
from src.chat.llm_client import LLMClient
from src.chat.analytics import AnalyticsAgent
from src.chat.pipeline import ChatPipeline


@lru_cache()
def get_predictor():
    return ChurnPredictor()


@lru_cache()
def get_llm_client():
    return LLMClient()


@lru_cache()
def get_analytics_agent():
    return AnalyticsAgent()


@lru_cache()
def get_pipeline():
    return ChatPipeline(
        llm=get_llm_client(),
        predictor=get_predictor(),
        analytics_agent=get_analytics_agent(),
    )
