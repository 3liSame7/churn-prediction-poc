import logging
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from typing import Optional, Dict, Any

from src.chat.pipeline import ChatPipeline
from src.chat.llm_client import strip_think_tags
from src.api.dependencies import get_pipeline
from src.api.cache import chat_cache

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponseModel(BaseModel):
    answer: str
    session_id: str
    features_extracted: Optional[Dict[str, Any]] = None
    prediction: Optional[Dict[str, Any]] = None
    intent: str = "prediction"


@router.post("/chat", response_model=ChatResponseModel)
def chat(request: ChatRequest,
         pipeline: ChatPipeline = Depends(get_pipeline)):
    try:
        # Validate empty message
        if not request.message or not request.message.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Message cannot be empty"
            )
        
        cache_key = chat_cache.make_key(request.message.strip().lower())
        cached = chat_cache.get(cache_key)
        if cached is not None:
            logger.info(f"Cache hit for chat request")
            return cached

        session_id = request.session_id or "single"
        result = pipeline.handle(request.message, session_id)

        response = ChatResponseModel(
            answer=strip_think_tags(result.message),
            session_id=result.session_id,
            features_extracted=result.features_extracted,
            prediction=result.prediction,
            intent=result.intent,
        )
        chat_cache.set(cache_key, response)
        logger.info(f"Chat request successful: intent={result.intent}, session={session_id}")
        return response
    
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    
    except ConnectionError as e:
        logger.error(f"LLM service connection error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to connect to language model service"
        )
    
    except TimeoutError as e:
        logger.error(f"LLM service timeout: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Language model service request timed out"
        )
    
    except Exception as e:
        logger.error(f"Unexpected error in chat: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during chat processing"
        )
