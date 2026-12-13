import re
from datetime import date, datetime
from typing import List, Optional, Literal, Any
from pydantic import BaseModel, Field, EmailStr, field_validator, model_validator

class PaginatedList(BaseModel):
    data: List[Any]
    total: int
    page: int
    limit: int

class Location(BaseModel):
    street: str = Field(..., min_length=5, max_length=100)
    city: str = Field(..., min_length=2, max_length=30)
    state: str = Field(..., min_length=2, max_length=30)
    country: str = Field(..., min_length=2, max_length=30)
    timezone: str

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        if not re.match(r"^[+-](?:[0-9]|1[0-4]):[0-5][0-9]$", v):
            raise ValueError("Invalid timezone format (e.g., +7:00, -1:00)")
        return v

class UserPreview(BaseModel):
    id: str
    title: Optional[Literal["mr", "miss", "dr", ""]] = ""
    firstName: str = Field(..., min_length=2, max_length=50)
    lastName: str = Field(..., min_length=2, max_length=50)
    picture: Optional[str] = None

    class Config:
        from_attributes = True

class UserCreate(BaseModel):
    title: Optional[Literal["mr", "miss", "dr", ""]] = ""
    firstName: str = Field(..., min_length=2, max_length=50)
    lastName: str = Field(..., min_length=2, max_length=50)
    email: EmailStr
    organization: Optional[str] = Field(None, min_length=2, max_length=100)
    dateOfBirth: Optional[str] = None
    phone: Optional[str] = None
    picture: Optional[str] = None
    location: Optional[Location] = None

    @field_validator("dateOfBirth")
    @classmethod
    def validate_dob(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            dob = date.fromisoformat(v[:10])
        except ValueError:
            raise ValueError("dateOfBirth must be a valid ISO date (YYYY-MM-DD)")
        if dob < date(1900, 1, 1) or dob > date.today():
            raise ValueError("dateOfBirth must be between 1900-01-01 and today")
        return v

class UserUpdate(BaseModel):
    title: Optional[Literal["mr", "miss", "dr", ""]] = None
    firstName: Optional[str] = Field(None, min_length=2, max_length=50)
    lastName: Optional[str] = Field(None, min_length=2, max_length=50)
    organization: Optional[str] = Field(None, min_length=2, max_length=100)
    dateOfBirth: Optional[str] = None
    phone: Optional[str] = None
    picture: Optional[str] = None
    location: Optional[Location] = None

    class Config:
        extra = "forbid"

class UserFull(UserPreview):
    email: EmailStr
    organization: Optional[str] = None
    dateOfBirth: Optional[str] = None
    registerDate: datetime
    phone: Optional[str] = None
    location: Optional[Location] = None

FrameworkType = Literal["pytorch", "tensorflow", "sklearn", "xgboost", "other"]

class ModelCreate(BaseModel):
    name: str = Field(..., min_length=3, max_length=50)
    description: Optional[str] = Field(None, min_length=6, max_length=1000)
    framework: FrameworkType
    version: str
    artifactUrl: Optional[str] = Field(None, min_length=6, max_length=200)
    downloads: int = Field(default=0, ge=0)
    tags: List[str] = Field(default_factory=list)
    owner: str

class ModelUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=3, max_length=50)
    description: Optional[str] = Field(None, min_length=6, max_length=1000)
    framework: Optional[FrameworkType] = None
    version: Optional[str] = None
    artifactUrl: Optional[str] = Field(None, min_length=6, max_length=200)
    downloads: Optional[int] = Field(None, ge=0)
    tags: Optional[List[str]] = None

    class Config:
        extra = "forbid"

class ModelPreview(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    framework: str
    version: str
    downloads: int
    tags: List[str]
    publishDate: datetime
    owner: UserPreview

class ModelFull(ModelPreview):
    artifactUrl: Optional[str] = None

MetricType = Literal["accuracy", "f1", "auc", "rmse", "mae"]

class EvaluationCreate(BaseModel):
    metric: MetricType
    value: float
    datasetName: Optional[str] = Field(None, min_length=2, max_length=100)
    comment: Optional[str] = Field(None, min_length=2, max_length=500)
    author: str
    model: str

    @model_validator(mode="after")
    def validate_metric_value(self):
        if self.metric in ("accuracy", "f1", "auc"):
            if not (0.0 <= self.value <= 1.0):
                raise ValueError(f"{self.metric} must be between 0 and 1")
        elif self.metric in ("rmse", "mae"):
            if self.value < 0.0:
                raise ValueError(f"{self.metric} must be >= 0")
        return self

class EvaluationFull(BaseModel):
    id: str
    metric: str
    value: float
    datasetName: Optional[str] = None
    comment: Optional[str] = None
    author: UserPreview
    model: str
    publishDate: datetime