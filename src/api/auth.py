import jwt
import time
from fastapi import HTTPException, Security, Depends
from fastapi.security import OAuth2PasswordBearer
from src.config.settings import settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/v1/auth/token")

SECRET_KEY = settings.API_KEY # Reusing key for simplicity, separate in prod
ALGORITHM = "HS256"

def create_access_token(data: dict, expires_delta: int = 3600):
    to_encode = data.copy()
    expire = time.time() + expires_delta
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token payload")
        return username
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Could not validate credentials")