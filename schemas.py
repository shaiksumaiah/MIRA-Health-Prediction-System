from pydantic import BaseModel, EmailStr, Field, field_validator
from datetime import date
from typing import Optional

class PatientBase(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    date_of_birth: date
    email: EmailStr
    glucose: float = Field(..., gt=0)
    haemoglobin: float = Field(..., gt=0)
    cholesterol: float = Field(..., gt=0)

    @field_validator('date_of_birth')
    @classmethod
    def validate_dob(cls, v):
        if v > date.today():
            raise ValueError('Date of birth cannot be in the future')
        return v

class PatientCreate(PatientBase):
    pass

class PatientUpdate(BaseModel):
    full_name: Optional[str] = None
    date_of_birth: Optional[date] = None
    email: Optional[EmailStr] = None
    glucose: Optional[float] = None
    haemoglobin: Optional[float] = None
    cholesterol: Optional[float] = None

class PatientResponse(PatientBase):
    id: int
    remarks: str

    class Config:
        from_attributes = True
