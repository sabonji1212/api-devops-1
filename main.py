import uuid
from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

import database as db_mod
import schemas

app = FastAPI(title="ML Model Registry REST API", version="1.1.0")

def get_db():
    db = db_mod.SessionLocal()
    try:
        yield db
    finally:
        db.close()

def validate_uuid(id_str: str):
    try:
        uuid.UUID(id_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="PARAMS_NOT_VALID")

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    is_param = all(err["loc"][0] in ("path", "query") for err in exc.errors())
    error_code = "PARAMS_NOT_VALID" if is_param else "BODY_NOT_VALID"
    return JSONResponse(status_code=400, content={"error": error_code, "details": exc.errors()})

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404 and exc.detail == "Not Found":
        return JSONResponse(status_code=404, content={"error": "PATH_NOT_FOUND"})
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "SERVER_ERROR"})

def to_model_preview(m: db_mod.ModelDB) -> dict:
    desc = m.description[:50] if m.description else None
    return {
        "id": m.id,
        "name": m.name,
        "description": desc,
        "framework": m.framework,
        "version": m.version,
        "downloads": m.downloads,
        "tags": m.tags or [],
        "publishDate": m.publishDate,
        "owner": schemas.UserPreview.model_validate(m.owner_rel),
    }

def to_model_full(m: db_mod.ModelDB) -> dict:
    data = to_model_preview(m)
    data["description"] = m.description
    data["artifactUrl"] = m.artifactUrl
    return data

def to_eval_full(e: db_mod.EvaluationDB) -> dict:
    return {
        "id": e.id,
        "metric": e.metric,
        "value": e.value,
        "datasetName": e.datasetName,
        "comment": e.comment,
        "author": schemas.UserPreview.model_validate(e.author_rel),
        "model": e.model_id,
        "publishDate": e.publishDate,
    }

@app.get("/users", response_model=schemas.PaginatedList)
def list_users(page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    total = db.query(db_mod.UserDB).count()
    users = db.query(db_mod.UserDB).order_by(db_mod.UserDB.registerDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [schemas.UserPreview.model_validate(u) for u in users], "total": total, "page": page, "limit": limit}

@app.get("/users/{user_id}", response_model=schemas.UserFull)
def get_user(user_id: str, db: Session = Depends(get_db)):
    validate_uuid(user_id)
    user = db.query(db_mod.UserDB).filter(db_mod.UserDB.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    return user

@app.post("/users", response_model=schemas.UserFull, status_code=201)
def create_user(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    user = db_mod.UserDB(**payload.model_dump())
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="BODY_NOT_VALID")
    return user

@app.patch("/users/{user_id}", response_model=schemas.UserFull)
def update_user(user_id: str, payload: schemas.UserUpdate, db: Session = Depends(get_db)):
    validate_uuid(user_id)
    user = db.query(db_mod.UserDB).filter(db_mod.UserDB.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(user, k, v)
    db.commit()
    db.refresh(user)
    return user

@app.delete("/users/{user_id}")
def delete_user(user_id: str, db: Session = Depends(get_db)):
    validate_uuid(user_id)
    user = db.query(db_mod.UserDB).filter(db_mod.UserDB.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    db.delete(user)
    db.commit()
    return {"id": user_id}

@app.get("/models", response_model=schemas.PaginatedList)
def list_models(page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    total = db.query(db_mod.ModelDB).count()
    models = db.query(db_mod.ModelDB).order_by(db_mod.ModelDB.publishDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [to_model_preview(m) for m in models], "total": total, "page": page, "limit": limit}

@app.get("/users/{user_id}/models", response_model=schemas.PaginatedList)
def list_models_by_user(user_id: str, page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    validate_uuid(user_id)
    if not db.query(db_mod.UserDB).filter(db_mod.UserDB.id == user_id).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    q = db.query(db_mod.ModelDB).filter(db_mod.ModelDB.owner_id == user_id)
    total = q.count()
    models = q.order_by(db_mod.ModelDB.publishDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [to_model_preview(m) for m in models], "total": total, "page": page, "limit": limit}

@app.get("/tags/{tag}/models", response_model=schemas.PaginatedList)
def list_models_by_tag(tag: str, page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    all_models = db.query(db_mod.ModelDB).order_by(db_mod.ModelDB.publishDate.desc()).all()
    filtered = [m for m in all_models if m.tags and tag in m.tags]
    sliced = filtered[page * limit : (page + 1) * limit]
    return {"data": [to_model_preview(m) for m in sliced], "total": len(filtered), "page": page, "limit": limit}

@app.get("/models/{model_id}", response_model=schemas.ModelFull)
def get_model(model_id: str, db: Session = Depends(get_db)):
    validate_uuid(model_id)
    model = db.query(db_mod.ModelDB).filter(db_mod.ModelDB.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    return to_model_full(model)

@app.post("/models", response_model=schemas.ModelFull, status_code=201)
def create_model(payload: schemas.ModelCreate, db: Session = Depends(get_db)):
    validate_uuid(payload.owner)
    if not db.query(db_mod.UserDB).filter(db_mod.UserDB.id == payload.owner).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    data = payload.model_dump()
    owner_id = data.pop("owner")
    model = db_mod.ModelDB(**data, owner_id=owner_id)
    db.add(model)
    db.commit()
    db.refresh(model)
    return to_model_full(model)

@app.patch("/models/{model_id}", response_model=schemas.ModelFull)
def update_model(model_id: str, payload: schemas.ModelUpdate, db: Session = Depends(get_db)):
    validate_uuid(model_id)
    model = db.query(db_mod.ModelDB).filter(db_mod.ModelDB.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(model, k, v)
    db.commit()
    db.refresh(model)
    return to_model_full(model)

@app.delete("/models/{model_id}")
def delete_model(model_id: str, db: Session = Depends(get_db)):
    validate_uuid(model_id)
    model = db.query(db_mod.ModelDB).filter(db_mod.ModelDB.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    db.delete(model)
    db.commit()
    return {"id": model_id}

@app.get("/evaluations", response_model=schemas.PaginatedList)
def list_evaluations(page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    total = db.query(db_mod.EvaluationDB).count()
    evals = db.query(db_mod.EvaluationDB).order_by(db_mod.EvaluationDB.publishDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [to_eval_full(e) for e in evals], "total": total, "page": page, "limit": limit}

@app.get("/models/{model_id}/evaluations", response_model=schemas.PaginatedList)
def list_evaluations_by_model(model_id: str, page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    validate_uuid(model_id)
    if not db.query(db_mod.ModelDB).filter(db_mod.ModelDB.id == model_id).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    q = db.query(db_mod.EvaluationDB).filter(db_mod.EvaluationDB.model_id == model_id)
    total = q.count()
    evals = q.order_by(db_mod.EvaluationDB.publishDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [to_eval_full(e) for e in evals], "total": total, "page": page, "limit": limit}

@app.get("/users/{user_id}/evaluations", response_model=schemas.PaginatedList)
def list_evaluations_by_user(user_id: str, page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    validate_uuid(user_id)
    if not db.query(db_mod.UserDB).filter(db_mod.UserDB.id == user_id).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    q = db.query(db_mod.EvaluationDB).filter(db_mod.EvaluationDB.author_id == user_id)
    total = q.count()
    evals = q.order_by(db_mod.EvaluationDB.publishDate.desc()).offset(page * limit).limit(limit).all()
    return {"data": [to_eval_full(e) for e in evals], "total": total, "page": page, "limit": limit}

@app.post("/evaluations", response_model=schemas.EvaluationFull, status_code=201)
def create_evaluation(payload: schemas.EvaluationCreate, db: Session = Depends(get_db)):
    validate_uuid(payload.author)
    validate_uuid(payload.model)
    if not db.query(db_mod.UserDB).filter(db_mod.UserDB.id == payload.author).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    if not db.query(db_mod.ModelDB).filter(db_mod.ModelDB.id == payload.model).first():
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    data = payload.model_dump()
    author_id, model_id = data.pop("author"), data.pop("model")
    ev = db_mod.EvaluationDB(**data, author_id=author_id, model_id=model_id)
    db.add(ev)
    db.commit()
    db.refresh(ev)
    return to_eval_full(ev)

@app.delete("/evaluations/{eval_id}")
def delete_evaluation(eval_id: str, db: Session = Depends(get_db)):
    validate_uuid(eval_id)
    ev = db.query(db_mod.EvaluationDB).filter(db_mod.EvaluationDB.id == eval_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="RESOURCE_NOT_FOUND")
    db.delete(ev)
    db.commit()
    return {"id": eval_id}

@app.get("/tags", response_model=schemas.PaginatedList)
def list_tags(page: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    models = db.query(db_mod.ModelDB).all()
    unique_tags = sorted({t for m in models if m.tags for t in m.tags})
    sliced = unique_tags[page * limit : (page + 1) * limit]
    return {"data": sliced, "total": len(unique_tags), "page": page, "limit": limit}
