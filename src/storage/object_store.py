from minio import Minio
from src.config.settings import settings
import io
import os

class ObjectStore:
    def __init__(self):
        self.client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_SECURE
        )
        self._ensure_buckets()

    def _ensure_buckets(self):
        for bucket in [settings.MINIO_BUCKET_RAW, settings.MINIO_BUCKET_CROPPED]:
            if not self.client.bucket_exists(bucket):
                self.client.make_bucket(bucket)

    def upload_file(self, file_path: str, bucket_name: str, object_name: str = None) -> str:
        if object_name is None:
            object_name = os.path.basename(file_path)
        
        self.client.fput_object(bucket_name, object_name, file_path)
        return object_name

    def upload_bytes(self, data: bytes, bucket_name: str, object_name: str) -> str:
        data_stream = io.BytesIO(data)
        self.client.put_object(
            bucket_name, 
            object_name, 
            data_stream, 
            length=len(data)
        )
        return object_name