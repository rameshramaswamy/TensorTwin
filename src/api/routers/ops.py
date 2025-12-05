import uuid
import time
from fastapi import APIRouter, UploadFile, File, Depends, Form, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List

from src.api.security import get_api_key
from src.storage.postgres_db import get_db
from src.storage.object_store import ObjectStore
from src.storage.models import User
from src.common.messaging import RabbitMQClient
from src.common.events import RawImageEvent
from src.config.settings import settings
from src.common.state import StateManager

router = APIRouter(dependencies=[Depends(get_api_key)])
mq_client = RabbitMQClient() # Singleton-ish connection



state_manager = StateManager()

@router.get("/jobs/{request_id}")
def get_job_status(request_id: str):
    status = state_manager.get_job_status(request_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return status

@router.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
async def ingest_images(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    username: str = Form(...),
    db: Session = Depends(get_db)
):
    """
    Asynchronous Ingestion.
    Returns 202 immediately. Processing happens in background workers.
    """
    # 1. Ensure User Exists
    user = db.query(User).filter_by(username=username).first()
    if not user:
        user = User(username=username)
        db.add(user)
        db.commit()
        db.refresh(user)

    request_id = str(uuid.uuid4())
    obj_store = ObjectStore()
    
    events_to_publish = []

    # 2. Upload Raw Files & Prepare Events
    for file in files:
        file_ext = file.filename.split('.')[-1]
        raw_fname = f"{uuid.uuid4()}.{file_ext}"
        
        # Stream upload to MinIO
        content = await file.read()
        obj_store.upload_bytes(content, settings.MINIO_BUCKET_RAW, raw_fname)
        
        # Create Event Payload
        event = RawImageEvent(
            request_id=request_id,
            user_id=user.id,
            timestamp=time.time(),
            file_path_raw=raw_fname,
            original_filename=file.filename
        )
        events_to_publish.append(event)

    # 3. Publish to RabbitMQ (in background to return HTTP fast)
    def publish_batch():
        for e in events_to_publish:
            mq_client.publish(settings.QUEUE_RAW_IMAGES, e.dict())

    background_tasks.add_task(publish_batch)

    return {
        "status": "accepted",
        "request_id": request_id,
        "message": f"Queued {len(files)} images for processing."
    }