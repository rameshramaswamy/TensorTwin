import uuid
import concurrent.futures
from typing import List
from sqlalchemy.orm import Session
import hashlib
from src.compute.vision_pipeline import VisionPipeline
from src.storage.object_store import ObjectStore
from src.storage.vector_store import VectorStore
from src.storage.models import ImageRecord, Embedding
from src.utils.logger import setup_logger
from src.utils.resilience import storage_retry_policy

logger = setup_logger("core.ingestion")

class IngestionService:
    def __init__(self):
        self.pipeline = VisionPipeline()
        self.obj_store = ObjectStore()
        self.vec_store = VectorStore()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)

    def _calculate_hash(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()
    
    @storage_retry_policy()
    def _safe_upload(self, data, bucket, name):
        """Wrapper to apply retry logic to uploads"""
        if isinstance(data, str): # It's a file path
            self.obj_store.upload_file(data, bucket, name)
        else: # It's bytes
            self.obj_store.upload_bytes(data, bucket, name)

    def ingest_batch(self, db: Session, image_paths: List[str], user_id: int):
        """
        Process multiple images in one go.
        """
        logger.info(f"Batch Ingestion: {len(image_paths)} images")
        
        # 1. Compute (Batch)
        results = self.pipeline.process_batch(image_paths)
        if not results:
            return 0

        success_count = 0
        
        # 2. Storage Loop
        # In Phase 1, we loop through results. In Phase 2, we will bulk insert.
        for res in results:
            try:
                base_uuid = str(uuid.uuid4())
                raw_fname = f"{base_uuid}_raw.jpg"
                crop_fname = f"{base_uuid}_aligned.webp"

                # Async Uploads with Retry
                f1 = self.executor.submit(self._safe_upload, res.original_path, "tensortwin-raw", raw_fname)
                f2 = self.executor.submit(self._safe_upload, res.aligned_image_bytes, "tensortwin-cropped", crop_fname)
                
                # DB Record
                img_record = ImageRecord(
                    user_id=user_id,
                    file_path_raw=raw_fname,
                    file_path_aligned=crop_fname
                )
                db.add(img_record)
                db.flush()

                # Vector Insert
                # (Retry logic handled inside VectorStore wrapper if needed, or we wrap this call too)
                vec_id = self.vec_store.insert_vector(res.embedding, img_record.id)

                # Wait for uploads
                concurrent.futures.wait([f1, f2], return_when=concurrent.futures.ALL_COMPLETED)
                
                # Check upload errors
                if f1.exception() or f2.exception():
                    raise Exception("File upload failed")

                # Link
                emb_record = Embedding(
                    image_id=img_record.id,
                    vector_id=vec_id,
                    model_version="resnet-batch-v1"
                )
                db.add(emb_record)
                success_count += 1
                
            except Exception as e:
                logger.error(f"Failed to ingest {res.original_path}: {e}")
                db.rollback()
                continue

        db.commit()
        return success_count
    

    def ingest_batch_memory(self, db: Session, files: List[tuple[str, bytes]], user_id: int):
        """
        Optimized Ingestion: Handles raw bytes.
        files: List of (filename, bytes)
        """
        unique_files = []
        skipped_count = 0

        # 1. Deduplication Filter
        for fname, fbytes in files:
            f_hash = self._calculate_hash(fbytes)
            
            # Check DB (Fast Index Lookup)
            existing = db.query(ImageRecord).filter(
                ImageRecord.user_id == user_id, 
                ImageRecord.file_hash == f_hash
            ).first()
            
            if existing:
                logger.info(f"Duplicate image detected ({fname}). Skipping compute.")
                skipped_count += 1
                continue
            
            unique_files.append((fname, fbytes, f_hash))

        if not unique_files:
            return skipped_count # All were duplicates

        filenames = [f[0] for f in files]
        file_bytes = [f[1] for f in unique_files]
        
        # 1. Compute (From RAM)
        results = self.pipeline.process_batch_memory(file_bytes)
        if not results:
            return 0

           # 2. Storage Loop
        # In Phase 1, we loop through results. In Phase 2, we will bulk insert.
        for res in results:
            try:
                base_uuid = str(uuid.uuid4())
                raw_fname = f"{base_uuid}_raw.jpg"
                crop_fname = f"{base_uuid}_aligned.webp"

                # Async Uploads with Retry
                f1 = self.executor.submit(self._safe_upload, res.original_path, "tensortwin-raw", raw_fname)
                f2 = self.executor.submit(self._safe_upload, res.aligned_image_bytes, "tensortwin-cropped", crop_fname)
                
                # DB Record
                img_record = ImageRecord(
                    user_id=user_id,
                    file_path_raw=raw_fname,
                    file_path_aligned=crop_fname
                )
                db.add(img_record)
                db.flush()

                # Vector Insert
                # (Retry logic handled inside VectorStore wrapper if needed, or we wrap this call too)
                vec_id = self.vec_store.insert_vector(res.embedding, img_record.id)

                # Wait for uploads
                concurrent.futures.wait([f1, f2], return_when=concurrent.futures.ALL_COMPLETED)
                
                # Check upload errors
                if f1.exception() or f2.exception():
                    raise Exception("File upload failed")

                # Link
                emb_record = Embedding(
                    image_id=img_record.id,
                    vector_id=vec_id,
                    model_version="resnet-batch-v1"
                )
                db.add(emb_record)
                success_count += 1
                
            except Exception as e:
                logger.error(f"Failed to ingest {res.original_path}: {e}")
                db.rollback()
                continue

        db.commit()
        return success_count + skipped_count 