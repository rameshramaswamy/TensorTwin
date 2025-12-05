import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi import Request
from src.utils.logger import setup_logger

logger = setup_logger("api.middleware")

class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # 1. Assign Request ID (Correlation ID)
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        
        # 2. Start Timer
        start_time = time.time()
        
        # 3. Process Request
        response = await call_next(request)
        
        # 4. Calculate Duration
        process_time = (time.time() - start_time) * 1000
        
        # 5. Add Headers to Response
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{process_time:.2f}ms"
        
        # 6. Structured Logging
        logger.info(
            f"Method={request.method} Path={request.url.path} "
            f"Status={response.status_code} Duration={process_time:.2f}ms "
            f"ReqID={request_id}"
        )
        
        return response