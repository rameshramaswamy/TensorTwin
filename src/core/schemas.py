from pydantic import BaseModel, Field
from typing import List, Optional

class DetectionResult(BaseModel):
    box: List[float] = Field(..., description="[x1, y1, x2, y2]")
    score: float
    landmarks: List[List[float]] # 5 points

class EmbeddingResult(BaseModel):
    """Data contract between Compute and Storage"""
    original_path: str
    aligned_image_bytes: bytes # WebP bytes
    embedding: List[float] = Field(..., min_items=512, max_items=512)
    detection_confidence: float
    bbox: List[float]

    class Config:
        arbitrary_types_allowed = True