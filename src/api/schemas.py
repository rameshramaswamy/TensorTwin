from pydantic import BaseModel
from typing import List, Optional

class HealthCheck(BaseModel):
    status: str
    version: str

class IngestResponse(BaseModel):
    status: str
    processed_count: int
    message: str

class SearchHitResponse(BaseModel):
    identity_name: Optional[str]
    confidence_score: float
    image_id: int
    thumbnail_url: str # We will construct a MinIO URL

class SearchResponse(BaseModel):
    query_processing_time_ms: float
    matches: List[SearchHitResponse]