import redis
import json
import time
from enum import Enum
from src.config.settings import settings

class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING_CPU = "PROCESSING_CPU"
    PROCESSING_GPU = "PROCESSING_GPU"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class StateManager:
    def __init__(self):
        self.redis = redis.Redis(
            host=settings.REDIS_HOST, 
            port=settings.REDIS_PORT, 
            decode_responses=True
        )

    def set_job_status(self, request_id: str, status: JobStatus, meta: dict = None):
        """Update the lifecycle state of an image request"""
        data = {
            "status": status,
            "updated_at": time.time()
        }
        if meta:
            data.update(meta)
        
        # Store as hash
        key = f"job:{request_id}"
        self.redis.hset(key, mapping={k: str(v) for k, v in data.items()})
        self.redis.expire(key, settings.JOB_EXPIRY)

    def get_job_status(self, request_id: str):
        return self.redis.hgetall(f"job:{request_id}")