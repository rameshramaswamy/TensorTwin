from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App
    PROJECT_NAME: str = "TensorTwin"
    
    # Postgres (Metadata)
    DB_USER: str = "admin"
    DB_PASSWORD: str = "password123"
    DB_HOST: str = "localhost"
    DB_PORT: str = "5432"
    DB_NAME: str = "tensortwin_meta"
    
    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    # MinIO (Object Storage)
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_BUCKET_RAW: str = "tensortwin-raw"
    MINIO_BUCKET_CROPPED: str = "tensortwin-cropped"
    MINIO_SECURE: bool = False

    # Milvus (Vector Storage)
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: str = "19530"
    MILVUS_COLLECTION: str = "identity_vectors"
    VECTOR_DIM: int = 512

    # Add optimization flag
    USE_FP16: bool = True 
    # Use standard WebP quality
    COMPRESSION_QUALITY: int = 90

    # Security
    API_KEY: str = "tensortwin-secret-key-change-me"
    ALLOWED_ORIGINS: list = ["*"] # Restrict in production
    
    # Limits
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: set = {"jpg", "jpeg", "png", "webp"}

    # Messaging
    RABBITMQ_HOST: str = "localhost"
    RABBITMQ_PORT: int = 5672
    RABBITMQ_USER: str = "guest"
    RABBITMQ_PASS: str = "guest"
    QUEUE_RAW_IMAGES: str = "tt_raw_images"
    QUEUE_ALIGNED_IMAGES: str = "tt_aligned_images"

    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    # RabbitMQ Enterprise Config
    RABBITMQ_RETRIES: int = 3
    DLX_EXCHANGE: str = "tt_dlx_exchange" # Dead Letter Exchange
    DLQ_SUFFIX: str = ".dlq"              # Suffix for dead queues

    # Redis Config
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379
    JOB_EXPIRY: int = 3600 # Keep job status for 1 hour

    # Logging
    LOG_LEVEL: str = "INFO"

    # Batching Optimization
    GPU_BATCH_SIZE: int = 32         # Process 32 images at once
    GPU_BATCH_TIMEOUT: float = 0.1   # Wait max 100ms to fill a batch
    
    # Worker Concurrency
    CPU_PREFETCH_COUNT: int = 5      # CPU handles multiple I/O downloads in parallel

    class Config:
        env_file = ".env"

settings = Settings()