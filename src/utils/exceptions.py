class TensorTwinError(Exception):
    """Base exception for the platform"""
    pass

class DetectionError(TensorTwinError):
    """Raised when face detection fails"""
    pass

class StorageError(TensorTwinError):
    """Raised when MinIO/DB/Milvus fails"""
    pass

class ModelError(TensorTwinError):
    """Raised when the Neural Net fails"""
    pass