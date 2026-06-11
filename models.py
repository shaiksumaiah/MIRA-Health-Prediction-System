from sqlalchemy import Column, Integer, String, Float, Date
from database import Base

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, index=True)
    date_of_birth = Column(Date)
    email = Column(String, unique=True, index=True)
    
    # Blood test results
    glucose = Column(Float)
    haemoglobin = Column(Float)
    cholesterol = Column(Float)
    
    # AI generated remarks
    remarks = Column(String)
