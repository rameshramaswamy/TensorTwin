from typing import List, Optional
from sqlalchemy.orm import Session
from pydantic import BaseModel

from src.compute.vision_pipeline import VisionPipeline
from src.storage.vector_store import VectorStore
from src.storage.models import ImageRecord, Embedding, User
from src.utils.logger import setup_logger
from src.utils.exceptions import TensorTwinError

logger = setup_logger("core.search")

# Internal DTO for Search Results
class SearchResult(BaseModel):
    user_id: int
    username: Optional[str]
    image_id: int
    score: float
    file_path: str

class SearchService:
    def __init__(self):
        # Reuse the optimized pipeline (Warm-up included)
        self.pipeline = VisionPipeline()
        self.vec_store = VectorStore()

    def search_identity(self, db: Session, image_path: str, limit: int = 5, threshold: float = 0.6) -> List[SearchResult]:
        """
        1. Compute Embedding (GPU)
        2. Vector Search (Milvus)
        3. Metadata Fetch (Postgres)
        """
        # 1. Compute Embedding
        # We reuse process_batch for consistency, even for single image
        results = self.pipeline.process_batch([image_path])
        if not results:
            raise TensorTwinError("No face detected in query image")
        
        query_vector = results[0].embedding

        # 2. Vector Search
        # Milvus returns list of results
        search_res = self.vec_store.collection.search(
            data=[query_vector], 
            anns_field="embedding", 
            param={"metric_type": "IP", "params": {"nprobe": 10}}, 
            limit=limit, 
            output_fields=["metadata_id"]
        )

        hits = search_res[0] # Results for the first (and only) query vector
        
        found_image_ids = []
        scores_map = {}

        for hit in hits:
            if hit.score > threshold:
                # metadata_id was stored in Phase 1 as the Postgres Image ID
                img_id = hit.entity.get("metadata_id")
                found_image_ids.append(img_id)
                scores_map[img_id] = hit.score

        if not found_image_ids:
            return []

        # 3. Metadata Hydration (Postgres)
        # SQL: SELECT * FROM images JOIN users ON ... WHERE images.id IN (...)
        records = db.query(ImageRecord, User)\
            .join(User, ImageRecord.user_id == User.id)\
            .filter(ImageRecord.id.in_(found_image_ids))\
            .all()

        # 4. Format Output
        output = []
        for img, user in records:
            output.append(SearchResult(
                user_id=user.id,
                username=user.username,
                image_id=img.id,
                score=scores_map[img.id],
                file_path=img.file_path_aligned
            ))
            
        # Sort by score desc
        output.sort(key=lambda x: x.score, reverse=True)
        return output