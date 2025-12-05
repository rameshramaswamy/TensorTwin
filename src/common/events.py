from pydantic import BaseModel
from typing import List, Optional

class BaseEvent(BaseModel):
    request_id: str
    user_id: int
    timestamp: float

class RawImageEvent(BaseEvent):
    """Payload for CPU Worker"""
    file_path_raw: str  # Path in MinIO
    original_filename: str

class AlignedImageEvent(BaseEvent):
    """Payload for GPU Worker"""
    file_path_aligned: str # Path in MinIO
    raw_event_id: str      # Trace back to original event
    detection_score: float
    bbox: List[float]