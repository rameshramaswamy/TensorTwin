from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from src.config.settings import settings
from src.storage.models import Base
from src.utils.logger import setup_logger

logger = setup_logger("storage.postgres")

# Enterprise Grade: Connection Pooling
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=20,           # Keep 20 connections open
    max_overflow=10,        # Allow 10 more during spikes
    pool_timeout=30,        # Wait 30s for a connection
    pool_pre_ping=True,     # Check connection health before using
    pool_recycle=1800       # Recycle connections every 30 mins to avoid stale sockets
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    logger.info("Initializing Relational Database Schema...")
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {str(e)}")
        raise
    finally:
        db.close()