from fastapi import APIRouter

from src.api.cache import predict_cache, chat_cache

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/cache/stats")
def cache_stats():
    """Return hit/miss statistics for both caches."""
    return {
        "predict_cache": predict_cache.stats(),
        "chat_cache": chat_cache.stats(),
    }
