from typing import Optional, List 
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, or_
from sqlalchemy.orm import selectinload, aliased, joinedload
from fastapi import HTTPException, status

from db.models.delegate_model import Department, Delegate
from schemas import department_schema
from util.text_processing import normalize_search_string

async def get_department_by_id(db: AsyncSession, department_id: int) -> Department:
    stmt = select(Department).where(Department.id == department_id)
    db_department = (await db.execute(stmt)).scalar_one_or_none()
    if not db_department:
        raise HTTPException(status_code=404, detail="Department not found")
    return db_department

async def create_department(db: AsyncSession, department_in: department_schema.DepartmentCreate):
    existing_dept = await db.scalar(
        select(Department).where(Department.department_code == department_in.department_code)
    )

    if existing_dept:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Department code '{department_in.department_code}' already exists."
        )
    department_data = department_in.model_dump(exclude={"representative", "representative_count"}, exclude_unset=True)
    
    db_department = Department(**department_data)

    db.add(db_department)
    await db.commit()
    await db.refresh(db_department)
    return db_department

async def get_all_departments(
    db: AsyncSession, 
    skip: int = 0, 
    limit: int = 100,
    search: Optional[str] = None
) -> department_schema.DepartmentPaginatedResponse:
    base_query = select(Department)
    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"
        base_query = base_query.where(
            or_(
                func.lower(func.unaccent(Department.name)).ilike(search_term),
                func.lower(func.unaccent(Department.description)).ilike(search_term)
            )
        )

    count_stmt = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_stmt)
    total = total_result.scalar_one()

    if total == 0:
        return department_schema.DepartmentPaginatedResponse(items=[], total=0)
    
    delegate_count_subquery = (
        select(
            Delegate.department_id,
            func.count(Delegate.id).label("delegate_count")
        )
        .group_by(Delegate.department_id)
        .subquery()
    )

    count_alias = aliased(delegate_count_subquery)
    
    stmt = (
        base_query
        .add_columns(
            func.coalesce(count_alias.c.delegate_count, 0).label("representative_count")
        )
        .outerjoin(count_alias, Department.id == count_alias.c.department_id)
        .order_by(Department.id.desc())
        .offset(skip)
        .limit(limit)
    )
    
    result = await db.execute(stmt)

    department_list = []
    for dept_obj, count in result.all():
        dept_schema = department_schema.DepartmentResponse.model_validate(dept_obj)
        dept_schema.representative_count = count
        department_list.append(dept_schema)
        
    return department_schema.DepartmentPaginatedResponse(
        items=department_list,
        total=total
    )

async def update_deparment(
    db: AsyncSession, 
    department_id: int, 
    dept_update: department_schema.DepartmentUpdate
):
    db_department = await get_department_by_id(db, department_id)
    
    update_data = dept_update.model_dump(exclude_unset=True)

    if "department_code" in update_data and update_data["department_code"] != db_department.department_code:
        new_code = update_data["department_code"]
        existing_code = await db.scalar(
            select(Department).where(Department.department_code == new_code)
        )

        if existing_code:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Department code '{new_code}' already exists."
            )
        
    for key, value in update_data.items():
        setattr(db_department, key, value)

    db.add(db_department)
    await db.commit()
    await db.refresh(db_department)
    return db_department

async def delete_department(
    db: AsyncSession, 
    department_id: str
):
    db_department = await get_department_by_id(db, department_id)
    
    has_delegates = await db.scalar(
        select(Delegate).where(Delegate.department_id == department_id).limit(1)
    )

    if has_delegates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete department. There are delegates assigned to it."
        )

    await db.delete(db_department)
    await db.commit()
    return {"detail": "Department deleted successfully"}

async def get_delegates_by_department(
    db: AsyncSession, 
    department_id: int,
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None
):
    await get_department_by_id(db, department_id)

    base_query = select(Delegate).where(Delegate.department_id == department_id)

    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"
        base_query = base_query.where(
            func.lower(func.unaccent(Delegate.full_name)).ilike(search_term)
        )

    count_stmt = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_stmt)
    total = total_result.scalar_one_or_none() or 0

    if total == 0:
        return {"items": [], "total": 0}
    
    data_stmt = (
        base_query.
        order_by(Delegate.full_name)
        .options(selectinload(Delegate.department))
        .offset(skip)
        .limit(limit)
    )

    data_result = await db.execute(data_stmt)
    items = data_result.scalars().all()

    return {"items": items, "total": total}

async def get_all_departments_for_selections(db: AsyncSession):
    stmt = select(Department).order_by(Department.name)
    result = await db.execute(stmt)
    return result.scalars().all()
    