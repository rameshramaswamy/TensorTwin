import sys
import os
import numpy as np
import io
import tritonclient.grpc as grpcclient
from PIL import Image
from torchvision import transforms
import torch
import structlog

sys.path.append(os.getcwd())

from src.common.messaging import RabbitMQClient
from src.common.events import AlignedImageEvent
from src.common.state import StateManager, JobStatus
from src.storage.object_store import ObjectStore
from src.storage.vector_store import VectorStore
from src.storage.postgres_db import get_db
from src.storage.models import ImageRecord, Embedding
from src.compute.modeling.backbone import IdentityEncoder
from src.config.settings import settings
import concurrent.futures

from typing import List
from sqlalchemy.orm import Session
from src.storage.postgres_db import SessionLocal 


logger = structlog.get_logger()

class GpuWorker:
    def __init__(self):
        self.mq = RabbitMQClient(consumer_queue=settings.QUEUE_ALIGNED_IMAGES)
        self.state = StateManager()
        self.obj_store = ObjectStore()
        
        # Singleton Vector Store (Retry logic built-in from Phase 1)
        self.vec_store = VectorStore() 
        
        logger.info("Initializing GPU Model...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.encoder = IdentityEncoder(pretrained=True).to(self.device).eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.db_session_factory = SessionLocal
        self.io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=16)

        # Connect to Triton instead of loading local PyTorch
        self.triton_host = os.getenv("TRITON_HOST", "localhost")
        self.triton_port = os.getenv("TRITON_PORT", "8001")
        self.triton_client = grpcclient.InferenceServerClient(
            url=f"{self.triton_host}:{self.triton_port}"
        )
        
        # Transform logic stays local (CPU)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])



    def _fetch_image(self, file_path: str) -> Image.Image:
        """
        Helper: Try Redis -> Failover to MinIO
        """
        # 1. Try Hot Cache (Redis)
        cache_key = f"hot_img:{file_path}"
        img_bytes = self.state.redis.get(cache_key) # Reads bytes directly
        
        # 2. Failover to Object Store (MinIO)
        if not img_bytes:
            # logger.debug(f"Cache miss for {file_path}")
            img_bytes = self.obj_store.get_object(settings.MINIO_BUCKET_CROPPED, file_path)
            
        return Image.open(io.BytesIO(img_bytes)).convert('RGB')
    
    def _run_triton_inference(self, batch_tensors: np.ndarray) -> np.ndarray:
        """
        Sends batch to Triton Server via gRPC.
        batch_tensors: numpy array (B, 3, 112, 112)
        """
        inputs = []
        inputs.append(grpcclient.InferInput('input', batch_tensors.shape, "FP32"))
        inputs[0].set_data_from_numpy(batch_tensors)

        outputs = []
        outputs.append(grpcclient.InferRequestedOutput('embedding'))

        # Call Triton
        results = self.triton_client.infer(
            model_name="identity_encoder",
            inputs=inputs,
            outputs=outputs
        )

        # Get Result as Numpy
        embeddings = results.as_numpy('embedding')
        
        # Normalize (L2) - Numpy version
        # (Usually done in model, but if model output isn't normalized, do it here)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms
    
    def process_batch(self, batch_data: List[dict]) -> bool:
        """
        Processes N images in ONE pass.
        """
        if not batch_data:
            return True

        # 1. Parallel I/O: Fetch all images concurrently
        # Instead of sequential loop, we blast requests to Redis/MinIO
        futures_map = {}
        for i, data in enumerate(batch_data):
            event = AlignedImageEvent(**data)
            self.state.set_job_status(event.request_id, JobStatus.PROCESSING_GPU)
            
            # Submit to pool
            f = self.io_pool.submit(self._fetch_image, event.file_path_aligned)
            futures_map[f] = i

        images = []
        valid_indices = []

        # Gather results
        for f in concurrent.futures.as_completed(futures_map):
            idx = futures_map[f]
            try:
                img_pil = f.result() # Blocks until this specific image is ready
                
                # Pre-processing (Resize/Tensor) on CPU threads
                tensor = self.transform(np.array(img_pil))
                images.append((idx, tensor)) # Keep track of index to maintain order
            except Exception as e:
                logger.error("Download Failed", error=str(e))
                # Handle error logic...

        if not images:
            return True

        # Sort back to original batch order (Critical for mapping metadata)
        images.sort(key=lambda x: x[0])
        ordered_tensors = [img[1] for img in images]
        valid_indices = [img[0] for img in images]

        # # 2. Batch Inference (GPU)
        # try:
        #     input_batch = torch.stack(ordered_tensors).to(self.device)
        #     with torch.no_grad():
        #         embeddings = self.encoder(input_batch)
        #         embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        #         vectors = embeddings.cpu().numpy().tolist()
        # except Exception:
        #     return False
        
        # Prepare Batch (Numpy)
        # Convert List[Tensor] -> Numpy Array
        # Triton expects raw numpy, not Torch Tensors
        batch_np = np.stack([t.numpy() for t in ordered_tensors])

        # Inference (Remote)
        try:
            vectors_np = self._run_triton_inference(batch_np)
            vectors = vectors_np.tolist()
        except Exception as e:
            logger.error("Triton Inference Failed", error=str(e))
            return False

        # 3. Bulk DB Transaction
        db: Session = self.db_session_factory()
        try:
            for idx_in_batch, vector in enumerate(vectors):
                # Map back to original event data
                original_idx = valid_indices[idx_in_batch]
                event = AlignedImageEvent(**batch_data[original_idx])
                
                # A. Metadata
                img_record = ImageRecord(
                    user_id=event.user_id,
                    file_path_raw=event.raw_event_id,
                    file_path_aligned=event.file_path_aligned
                )
                db.add(img_record)
                db.flush() 

                # B. Vector Store (Individual inserts needed for most Vector DBs unless bulk API used)
                # Optimization: Milvus supports bulk insert, but for simplicity/reliability we loop here
                # or enable Milvus bulk Insert buffer in VectorStore
                vec_id = self.vec_store.insert_vector(vector, img_record.id)

                # C. Link
                emb_record = Embedding(
                    image_id=img_record.id,
                    vector_id=vec_id,
                    model_version="resnet-batch-v2"
                )
                db.add(emb_record)
                
                # D. State Update
                self.state.set_job_status(event.request_id, JobStatus.COMPLETED, {"image_id": img_record.id})

            db.commit()
            log.info("Batch Success")
            return True

        except Exception as e:
            db.rollback()
            log.error("Bulk DB Transaction Failed", error=str(e))
            return False
        finally:
            db.close()

    def start(self):
        logger.info(f"🚀 GPU Worker Started. Batch Size: {settings.GPU_BATCH_SIZE}")
        # Use the new Batch Consumer
        self.mq.consume_batch(
            self.process_batch, 
            batch_size=settings.GPU_BATCH_SIZE, 
            timeout=settings.GPU_BATCH_TIMEOUT
        )

if __name__ == "__main__":
    GpuWorker().start()