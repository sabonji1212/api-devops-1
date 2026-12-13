import uuid
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# 1. Database connection (creates a local SQLite file named ml_registry.db)
DATABASE_URL = "sqlite:///./ml_registry.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# 2. Helper function to auto-generate unique string IDs
def gen_uuid() -> str:
    return str(uuid.uuid4())

# 3. Users Table
class UserDB(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=gen_uuid)
    title = Column(String, default="")
    firstName = Column(String(50), nullable=False)
    lastName = Column(String(50), nullable=False)
    email = Column(String, unique=True, nullable=False)
    organization = Column(String(100), nullable=True)
    dateOfBirth = Column(String, nullable=True)
    registerDate = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    phone = Column(String, nullable=True)
    picture = Column(String, nullable=True)
    location = Column(JSON, nullable=True)

    # Relationships (1 User -> Many Models, 1 User -> Many Evaluations)
    models = relationship("ModelDB", back_populates="owner_rel", cascade="all, delete-orphan")
    evaluations = relationship("EvaluationDB", back_populates="author_rel", cascade="all, delete-orphan")

# 4. ML Models Table
class ModelDB(Base):
    __tablename__ = "models"

    id = Column(String, primary_key=True, default=gen_uuid)
    name = Column(String(50), nullable=False)
    description = Column(String(1000), nullable=True)
    framework = Column(String, nullable=False)
    version = Column(String, nullable=False)
    artifactUrl = Column(String(200), nullable=True)
    downloads = Column(Integer, default=0)
    tags = Column(JSON, default=list)
    publishDate = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    owner_id = Column(String, ForeignKey("users.id"), nullable=False)

    # Relationships
    owner_rel = relationship("UserDB", back_populates="models")
    evaluations = relationship("EvaluationDB", back_populates="model_rel", cascade="all, delete-orphan")

# 5. Evaluations Table
class EvaluationDB(Base):
    __tablename__ = "evaluations"

    id = Column(String, primary_key=True, default=gen_uuid)
    metric = Column(String, nullable=False)
    value = Column(Float, nullable=False)
    datasetName = Column(String(100), nullable=True)
    comment = Column(String(500), nullable=True)
    publishDate = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    author_id = Column(String, ForeignKey("users.id"), nullable=False)
    model_id = Column(String, ForeignKey("models.id"), nullable=False)

    # Relationships
    author_rel = relationship("UserDB", back_populates="evaluations")
    model_rel = relationship("ModelDB", back_populates="evaluations")

# 6. Create all tables in the database if they don't exist yet
Base.metadata.create_all(bind=engine)