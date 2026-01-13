from datetime import timedelta
from fastapi import APIRouter, Depends, HTTPException, status, Response, Cookie
from fastapi.security import OAuth2PasswordRequestForm
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession
from services import admin_service, auth_service
from schemas.auth_schema import AdminResponse, LoginResponse
from core.config import settings
from api import deps

router = APIRouter(prefix="/auth", tags=["Authentication"])

@router.post("/token", response_model=LoginResponse)
async def login_for_access_token(
    response: Response,
    db: AsyncSession = Depends(deps.get_db),
    form_data: OAuth2PasswordRequestForm = Depends()
):
    admin = await admin_service.authenticate_admin(
        db, 
        username=form_data.username, 
        password=form_data.password
    )

    if not admin:
        raise HTTPException(
           status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"}, 
        )
    
    access_token = auth_service.create_access_token(
        subject=admin.username,
        extra_data={"role": admin.role.name if admin.role else "Unknown"}
    )
    refresh_token = auth_service.create_refresh_token(subject=admin.username)

    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        samesite='strict',
        secure=False,  # Đặt True nếu chạy HTTPS production
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": AdminResponse.model_validate(admin) 
    }

@router.post("/refresh", response_model=LoginResponse)
async def refresh_access_token(
    response: Response,
    db: AsyncSession = Depends(deps.get_db),
    refresh_token: Optional[str] = Cookie(None)
):
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Refresh token is missing")
    
    username = auth_service.verify_token(refresh_token, expected_type="refresh")
    if not username: 
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    
    admin = await admin_service.get_admin_by_username(db, username)
    if not admin or not admin.is_active:
        raise HTTPException(status_code=401, detail="User inactive or not found")
    
    new_access_token = auth_service.create_access_token(
        subject=admin.username,
        extra_data={"role": admin.role.name if admin.role else "Unknown"}
    )

    new_refresh_token = auth_service.create_refresh_token(subject=admin.username)
    response.set_cookie(
        key="refresh_token",
        value=new_refresh_token,
        httponly=True,
        samesite='strict',
        secure=False
    )

    return {
        "access_token": new_access_token,
        "token_type": "bearer",
        "user": AdminResponse.model_validate(admin)
    }

@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(
        key="refresh_token",
        httponly=True,
        samesite='strict',
        secure=False
    )
    return {"message": "Successfully logged out"}