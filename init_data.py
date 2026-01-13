import asyncio
import sys
import os

sys.path.append(os.getcwd())

from sqlalchemy import select
from db.session import AsyncSessionLocal
from db.models.auth_model import Admin, Role
from services.auth_service import get_password_hash

async def init_db():
    async with AsyncSessionLocal() as db:
        role_stmt = select(Role).where(Role.name == "SuperAdmin")
        role = (await db.execute(role_stmt)).scalar_one_or_none()

        if not role:
            role = Role(name="SuperAdmin", description="Quản trị viên hệ thống")
            db.add(role)
            await db.commit()
            await db.refresh(role)
        
        admin_stmt = select(Admin).where(Admin.username == "admin")
        admin = (await db.execute(admin_stmt)).scalar_one_or_none()

        if not admin:
            admin = Admin(
                username="admin",
                hashed_password=get_password_hash("123"),
                full_name="System Administrator",
                role_id=role.id,
                is_active=True
            )

        db.add(admin)
        await db.commit()

if __name__ == "__main__":
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
    loop.run_until_complete(init_db())