from typing import Optional, Generator
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends, HTTPException, status, Request
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

from db.session import AsyncSessionLocal
from core.config import settings
from db.models.auth_model import Admin
from services import admin_service
from schemas import auth_schema

from logger import logger

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)

async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as db:
        try:
            yield db
        finally:
            await db.close()

async def get_token_from_request(
    request: Request,
    token_from_header: Optional[str] = Depends(oauth2_scheme)
) -> Optional[str]:
    """
    Logic thông minh:
    1. Ưu tiên lấy token từ Header (cho Mobile App / Swagger UI / Postman).
    2. Nếu không có, lấy từ Cookie 'access_token' (cho Web Browser).
    """
    if token_from_header:
        return token_from_header
    
    cookie_token = request.cookies.get("access_token")

    if cookie_token:
        if cookie_token.startswith("Bearer "):
            return cookie_token.split(" ")[1]
        return cookie_token

    return None

async def get_current_admin(
    db: AsyncSession = Depends(get_db),
    token: str = Depends(get_token_from_request)
) -> Admin:  
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if token is None:
        raise credentials_exception

    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        username: str = payload.get("sub")

        if username is None:
            raise credentials_exception
        token_data = auth_schema.TokenData(username=username)
    except JWTError as e:
        logger.error(f"DEBUG JWT ERROR: {str(e)}")
        raise credentials_exception

    admin = await admin_service.get_admin_by_username(db=db, username=token_data.username)
    if admin is None:
        raise credentials_exception
    
    if not admin.is_active:
       raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, 
            detail="User account is inactive"
        ) 
    
    return admin

async def get_current_superuser(
    current_admin: Admin = Depends(get_current_admin),
) -> Admin:
    
    if current_admin.role.name != "SuperAdmin": 
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, 
            detail="The user doesn't have enough privileges"
        )
    return current_admin

