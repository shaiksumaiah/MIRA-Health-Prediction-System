from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
import pickle
import pandas as pd
import os

import models
import schemas
from database import engine, get_db

# Create DB tables
models.Base.metadata.create_all(bind=engine)

# ML model holder
model_path = "ml_model/health_predictor.pkl"
ml_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model on startup."""
    global ml_model
    try:
        with open(model_path, 'rb') as f:
            ml_model = pickle.load(f)
        print("[OK] ML Model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}. Run train_model.py first.")
    yield

app = FastAPI(title="MIRA Health Prediction API", lifespan=lifespan)

def predict_health_risk(glucose: float, haemoglobin: float, cholesterol: float) -> str:
    """Run the trained RandomForest model to predict health risk."""
    if ml_model is None:
        return "Model not loaded — run train_model.py"
    df = pd.DataFrame(
        [[glucose, haemoglobin, cholesterol]],
        columns=['glucose', 'haemoglobin', 'cholesterol']
    )
    return str(ml_model.predict(df)[0])

# Serve UI
app.mount("/static", StaticFiles(directory="templates"), name="static")

@app.get("/", response_class=FileResponse)
def read_root():
    return FileResponse("templates/index.html")

# API Routes
@app.post("/api/patients", response_model=schemas.PatientResponse)
def create_patient(patient: schemas.PatientCreate, db: Session = Depends(get_db)):
    # Check if email exists
    db_patient = db.query(models.Patient).filter(models.Patient.email == patient.email).first()
    if db_patient:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Predict remarks using ML
    remarks = predict_health_risk(patient.glucose, patient.haemoglobin, patient.cholesterol)
    
    # Save to DB
    new_patient = models.Patient(
        **patient.model_dump(),
        remarks=remarks
    )
    db.add(new_patient)
    db.commit()
    db.refresh(new_patient)
    return new_patient

@app.get("/api/patients", response_model=list[schemas.PatientResponse])
def get_patients(db: Session = Depends(get_db)):
    patients = db.query(models.Patient).all()
    return patients

@app.get("/api/patients/{patient_id}", response_model=schemas.PatientResponse)
def get_patient(patient_id: int, db: Session = Depends(get_db)):
    patient = db.query(models.Patient).filter(models.Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient

@app.put("/api/patients/{patient_id}", response_model=schemas.PatientResponse)
def update_patient(patient_id: int, patient_update: schemas.PatientUpdate, db: Session = Depends(get_db)):
    db_patient = db.query(models.Patient).filter(models.Patient.id == patient_id).first()
    if not db_patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    update_data = patient_update.model_dump(exclude_unset=True)

    # Check email uniqueness if email is being changed
    if 'email' in update_data and update_data['email'] != db_patient.email:
        existing = db.query(models.Patient).filter(models.Patient.email == update_data['email']).first()
        if existing:
            raise HTTPException(status_code=400, detail="Email already in use by another patient")

    for key, value in update_data.items():
        setattr(db_patient, key, value)

    # Re-run AI prediction whenever any blood test value changes
    if any(k in update_data for k in ['glucose', 'haemoglobin', 'cholesterol']):
        db_patient.remarks = predict_health_risk(
            db_patient.glucose,
            db_patient.haemoglobin,
            db_patient.cholesterol
        )

    db.commit()
    db.refresh(db_patient)
    return db_patient

@app.delete("/api/patients/{patient_id}")
def delete_patient(patient_id: int, db: Session = Depends(get_db)):
    db_patient = db.query(models.Patient).filter(models.Patient.id == patient_id).first()
    if not db_patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    db.delete(db_patient)
    db.commit()
    return {"message": "Patient deleted successfully"}
