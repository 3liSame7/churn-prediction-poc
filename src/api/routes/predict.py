import logging
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError

from src.data.schema import CustomerFeatures, PredictionResult
from src.ml.predictor import ChurnPredictor
from src.api.dependencies import get_predictor
from src.api.cache import predict_cache

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post("/predict", response_model=PredictionResult)
def predict_churn(features: CustomerFeatures,
                  predictor: ChurnPredictor = Depends(get_predictor)):
    try:
        cache_key = predict_cache.make_key(features.model_dump())
        cached = predict_cache.get(cache_key)
        if cached is not None:
            logger.info(f"Cache hit for prediction request")
            return cached

        result = predictor.predict(features)
        predict_cache.set(cache_key, result)
        logger.info(f"Prediction successful: {result.churn} (prob: {result.probability:.4f})")
        return result
    
    except ValidationError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid customer features: {str(e)}"
        )
    
    except FileNotFoundError as e:
        logger.error(f"Model files not found: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service unavailable: model not loaded"
        )
    
    except Exception as e:
        logger.error(f"Unexpected error in predict_churn: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during prediction"
        )
