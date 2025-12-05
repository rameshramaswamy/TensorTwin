import sys
import os
import cv2
import numpy as np
import io
from PIL import Image
import structlog

sys.path.append(os.getcwd())

from src.common.messaging import RabbitMQClient
from src.common.events import RawImageEvent, AlignedImageEvent
from src.common.state import StateManager, JobStatus
from src.storage.object_store import ObjectStore
from src.compute.preprocessing.detector import FaceDetector
from src.compute.preprocessing.aligner import FaceAligner
from src.config.settings import settings

logger = structlog.get_logger()

class CpuWorker:
    def __init__(self):
        self.mq = RabbitMQClient(consumer_queue=settings.QUEUE_RAW_IMAGES)
        self.state = StateManager()
        self.obj_store = ObjectStore()
        
        logger.info("Initializing CPU Models...")
        self.detector = FaceDetector(device='cpu')
        self.aligner = FaceAligner()

    def process(self, data: dict) -> bool:
        """Returns True if success, False if fatal error (DLQ)"""
        event = RawImageEvent(**data)
        log = logger.bind(req_id=event.request_id)
        
        # Update State
        self.state.set_job_status(event.request_id, JobStatus.PROCESSING_CPU)

        try:
            # 1. Fetch
            try:
                img_bytes = self.obj_store.get_object(settings.MINIO_BUCKET_RAW, event.file_path_raw)
                img_pil = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            except Exception as e:
                log.error("Download Failed", error=str(e))
                # Retryable? Maybe. For now, fail to DLQ.
                return False

            # 2. Detect
            detections = self.detector.detect(img_pil)
            if not detections:
                log.warning("No Face Detected")
                self.state.set_job_status(event.request_id, JobStatus.FAILED, {"reason": "No face detected"})
                return True # We Ack it because it's not a system error, just bad data.

            best_face = max(detections, key=lambda x: x['score'])
            
            # 3. Align
            aligned_face = self.aligner.align(np.array(img_pil), best_face['landmarks'])
            
            # 4. Upload
            _, buf = cv2.imencode('.webp', cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR))
            aligned_fname = f"aligned_{os.path.basename(event.file_path_raw).split('.')[0]}.webp"
            self.obj_store.upload_bytes(buf.tobytes(), settings.MINIO_BUCKET_CROPPED, aligned_fname)

            # 5. Publish
            next_event = AlignedImageEvent(
                request_id=event.request_id,
                user_id=event.user_id,
                timestamp=event.timestamp,
                file_path_aligned=aligned_fname,
                raw_event_id=event.file_path_raw,
                detection_score=best_face['score'],
                bbox=best_face['box']
            )
            
            self.mq.publish(settings.QUEUE_ALIGNED_IMAGES, next_event.dict())
            log.info("CPU Process Success")
            return True

        except Exception as e:
            log.error("CPU Worker Logic Error", error=str(e))
            self.state.set_job_status(event.request_id, JobStatus.FAILED, {"error": str(e)})
            return False # Send to DLQ

    def start(self):
        logger.info("🚀 CPU Worker Started with Prefetching...")
        # Optimization: Prefetch 5 messages to mask MinIO download latency
        self.mq.channel.basic_qos(prefetch_count=settings.CPU_PREFETCH_COUNT)
        self.mq.consume(self.process)

if __name__ == "__main__":
    CpuWorker().start()