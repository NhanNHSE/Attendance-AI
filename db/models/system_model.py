from sqlalchemy import Column, String, Integer, JSON
from db.base import Base

class AuditLog(Base):
    __tablename__ = "audit_logs"
    
    actor_id = Column(Integer) 
    actor_name = Column(String(255))
    action = Column(String(50)) 
    target_table = Column(String(50)) 
    target_id = Column(Integer)
    changes = Column(JSON)
    ip_address = Column(String(45), nullable=True)
