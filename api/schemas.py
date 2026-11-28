"""Pydantic request/response models for the FastAPI service."""
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class EmployeeInput(BaseModel):
    """12 required fields + optional extra HR fields (defaults = training median/mode)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "Age": 29, "Department": "Sales", "JobRole": "Sales Executive", "MonthlyIncome": 2500,
        "JobSatisfaction": 1, "YearsAtCompany": 1, "WorkLifeBalance": 2, "OverTime": "Yes",
        "JobInvolvement": 2, "EnvironmentSatisfaction": 1, "TotalWorkingYears": 4,
        "YearsSinceLastPromotion": 1}})

    # ---- required ----
    Age: int = Field(..., ge=18, le=70)
    Department: str
    JobRole: str
    MonthlyIncome: float = Field(..., gt=0, le=200000)
    JobSatisfaction: int = Field(..., ge=1, le=4, description="1=Low ... 4=Very High")
    YearsAtCompany: float = Field(..., ge=0, le=60)
    WorkLifeBalance: int = Field(..., ge=1, le=4)
    OverTime: str = Field(..., description="Yes or No")
    JobInvolvement: int = Field(..., ge=1, le=4)
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4)
    TotalWorkingYears: float = Field(..., ge=0, le=60)
    YearsSinceLastPromotion: float = Field(..., ge=0, le=60)
    # ---- optional ----
    Gender: Optional[str] = None
    MaritalStatus: Optional[str] = None
    EducationField: Optional[str] = None
    BusinessTravel: Optional[str] = None
    Education: Optional[int] = Field(None, ge=1, le=5)
    JobLevel: Optional[int] = Field(None, ge=1, le=5)
    DistanceFromHome: Optional[float] = Field(None, ge=0, le=200)
    DailyRate: Optional[float] = Field(None, ge=0)
    HourlyRate: Optional[float] = Field(None, ge=0)
    MonthlyRate: Optional[float] = Field(None, ge=0)
    NumCompaniesWorked: Optional[int] = Field(None, ge=0, le=40)
    PercentSalaryHike: Optional[float] = Field(None, ge=0, le=100)
    PerformanceRating: Optional[int] = Field(None, ge=1, le=4)
    RelationshipSatisfaction: Optional[int] = Field(None, ge=1, le=4)
    StockOptionLevel: Optional[int] = Field(None, ge=0, le=3)
    TrainingTimesLastYear: Optional[int] = Field(None, ge=0, le=20)
    YearsInCurrentRole: Optional[float] = Field(None, ge=0, le=60)
    YearsWithCurrManager: Optional[float] = Field(None, ge=0, le=60)


class Factor(BaseModel):
    feature: str
    value: Any
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    attrition_probability: float
    prediction: str
    risk_category: str
    model: str
    thresholds: dict
    top_factors: List[Factor] = []


class BatchRequest(BaseModel):
    employees: List[EmployeeInput] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: Optional[str] = None
    trained_at: Optional[str] = None
