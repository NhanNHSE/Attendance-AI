from sqlalchemy import Column, String, Boolean, ForeignKey, Integer
from sqlalchemy.orm import relationship
from db.base import Base

class Role(Base):
    __tablename__ = "roles"
    name = Column(String(50), unique=True, index=True, nullable=False) # VD: SuperAdmin, Manager, Receptionist
    description = Column(String(255))
    
    admins = relationship("Admin", back_populates="role")

class Admin(Base):
    __tablename__ = "admins"
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    
    role_id = Column(Integer, ForeignKey("roles.id"))
    role = relationship("Role", back_populates="admins")
