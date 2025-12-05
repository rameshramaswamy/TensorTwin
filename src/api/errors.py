from fastapi import Request, status
from fastapi.responses import JSONResponse
from src.utils.exceptions import TensorTwinError, DetectionError, StorageError

async def tensor_twin_exception_handler(request: Request, exc: TensorTwinError):
    """Handle internal domain errors"""
    error_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    
    if isinstance(exc, DetectionError):
        error_code = status.HTTP_400_BAD_REQUEST # User sent a bad image
    elif isinstance(exc, StorageError):
        error_code = status.HTTP_503_SERVICE_UNAVAILABLE # DB/MinIO is down
        
    return JSONResponse(
        status_code=error_code,
        content={
            "error": exc.__class__.__name__,
            "message": str(exc),
            "request_id": request.headers.get("X-Request-ID", "unknown")
        }
    )

async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all for unexpected bugs"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred. Please contact support.",
            "request_id": request.headers.get("X-Request-ID", "unknown")
        }
    )