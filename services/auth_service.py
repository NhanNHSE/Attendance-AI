from datetime import datetime, timedelta, timezone
from typing import Optional, Union, Any
from jose import jwt
from passlib.context import CryptContext
from core.config import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def create_token(
    subject: Union[str, Any], 
    token_type: str, 
    expires_delta: Optional[timedelta] = None,
    extra_data: dict = None, 
) -> str:
    expire = datetime.now(timezone.utc) + expires_delta

    to_encode = {
        "exp": expire, 
        "sub": str(subject),
        "type": token_type
    }

    if extra_data:
        to_encode.update(extra_data)
        
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    
    return encoded_jwt

def create_access_token(
    subject: Union[str, Any],
    extra_data: dict = None
) -> str:
    return create_token(
        subject=subject,
        token_type="access",
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
        extra_data=extra_data
    )

def create_refresh_token(subject: Union[str, Any]) -> str:
    return create_token(
        subject=subject,
        token_type="refresh",
        expires_delta=timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    )

def verify_token(token: str, expected_type: str = "access") -> Optional[str]:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        token_type = payload.get("type")
        username = payload.get("sub")

        if token_type != expected_type:
            return None
        
        return username
    except Exception:
        return None

    