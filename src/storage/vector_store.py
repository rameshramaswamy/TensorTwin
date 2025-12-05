from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from src.config.settings import settings
from src.utils.logger import setup_logger
from src.utils.exceptions import StorageError

logger = setup_logger("storage.milvus")

class VectorStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VectorStore, cls).__new__(cls)
            cls._instance._connect()
        return cls._instance

    def _connect(self):
        try:
            connections.connect("default", host=settings.MILVUS_HOST, port=settings.MILVUS_PORT)
            self._init_collection()
            logger.info(f"Connected to Milvus at {settings.MILVUS_HOST}")
        except Exception as e:
            logger.critical(f"Failed to connect to Milvus: {str(e)}")
            raise StorageError(f"Vector Store Connection Failed: {str(e)}")

    def _init_collection(self):
        if not utility.has_collection(settings.MILVUS_COLLECTION):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.VECTOR_DIM),
                FieldSchema(name="metadata_id", dtype=DataType.INT64)
            ]
            schema = CollectionSchema(fields, "Identity Embeddings")
            self.collection = Collection(settings.MILVUS_COLLECTION, schema)
            
            # Indexing (HNSW)
            index_params = {
                "metric_type": "IP", 
                "index_type": "HNSW", 
                "params": {"M": 16, "efConstruction": 200}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
            self.collection.load()
        else:
            self.collection = Collection(settings.MILVUS_COLLECTION)
            self.collection.load()

    def insert_vector(self, vector: list, metadata_id: int) -> int:
        try:
            res = self.collection.insert([[vector], [metadata_id]])
            # Flush strictly only for low-volume checks; remove in high-scale batching
            self.collection.flush() 
            return res.primary_keys[0]
        except Exception as e:
            logger.error(f"Vector insertion failed: {str(e)}")
            raise StorageError(f"Milvus Insert Error: {str(e)}")