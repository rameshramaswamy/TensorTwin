import argparse
import sys
import os

# Fix path
sys.path.append(os.getcwd())

from src.core.ingestion import IngestionService
from src.storage.postgres_db import init_db, get_db
from src.storage.models import User
from src.utils.logger import setup_logger

logger = setup_logger("interface.cli")

def main():
    parser = argparse.ArgumentParser(description="TensorTwin Enterprise CLI")
    parser.add_argument("--images", nargs='+', required=True, help="List of image paths")
    parser.add_argument("--user", type=str, default="admin")
    args = parser.parse_args()

    # Bootstrap
    init_db()
    service = IngestionService()
    
    # DB Context
    db = next(get_db())
    
    # Ensure User Exists (Mock logic for Phase 1)
    user = db.query(User).filter_by(username=args.user).first()
    if not user:
        user = User(username=args.user)
        db.add(user)
        db.commit()
        db.refresh(user)

    # Run Service
    try:
        count = service.ingest_batch(db, args.images, user.id)
        print(f"✅ Batch Complete. Successfully ingested {count}/{len(args.images)} images.")
    except Exception as e:
        print(f"❌ Batch Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()