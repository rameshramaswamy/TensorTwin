from fastapi import APIRouter
from src.config.settings import settings

router = APIRouter()

@router.get("/health")
def health_check():
    return {"status": "ok", "project": settings.PROJECT_NAME, "version": "0.2.0"}