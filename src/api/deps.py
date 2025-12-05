from typing import Generator
from fastapi import Request
from src.storage.postgres_db import get_db
from src.core.ingestion import IngestionService
from src.core.search import SearchService
from cachetools import TTLCache, cached
from sqlalchemy.orm import Session
from src.storage.models import User

user_cache = TTLCache(maxsize=1000, ttl=300)
# Singleton instances to avoid reloading models on every request
_ingest_service = None
_search_service = None

def get_ingestion_service() -> IngestionService:
    global _ingest_service
    if _ingest_service is None:
        _ingest_service = IngestionService()
    return _ingest_service

def get_search_service() -> SearchService:
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
    return _search_service

@cached(cache=user_cache)
def get_cached_user_id(db: Session, username: str) -> int:
    """
    Look up user ID. Cached in memory.
    Note: Pass 'db' carefully. SQLAlchemy sessions aren't thread-safe 
    cached keys usually need immutable args. 
    Ideally, cache purely based on username if DB is consistent.
    """
    # For robust caching, we avoid caching the Session object logic directly
    # simpler approach:
    return None # Logic moved to wrapper below

def get_user_by_name(db: Session, username: str):
    # Check cache manually
    if username in user_cache:
        return user_cache[username]
    
    user = db.query(User).filter_by(username=username).first()
    if user:
        user_cache[username] = user
        return user
    return None