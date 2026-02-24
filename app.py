"""
FastAPI application for the Financial Document Analyser.

Endpoints:
  POST /api/v1/analyse          — Upload and queue a document for analysis
  GET  /api/v1/jobs/{job_id}    — Check job status and retrieve results
  GET  /api/v1/jobs             — List all jobs (paginated)
  DELETE /api/v1/jobs/{job_id}  — Delete a job and its results
  POST /api/v1/users            — Create an API user (admin only)
  GET  /health                  — Health check
"""

import os
import uuid
import secrets
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.config import settings
from src.models.database import create_tables, get_db, AnalysisJob, AnalysisStatus, User


# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Financial Document Analyser API",
    description=(
        "AI-powered financial document analysis using CrewAI. "
        "Upload a PDF or text financial document and receive a structured analysis report."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    create_tables()
    os.makedirs(settings.upload_dir, exist_ok=True)
    warnings = settings.validate_config()
    for w in warnings:
        print(f"⚠️  {w}")


# ── Pydantic schemas ───────────────────────────────────────────────────────────

class JobResponse(BaseModel):
    id: str
    filename: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class JobResultResponse(JobResponse):
    report_markdown: Optional[str] = None
    metrics: Optional[dict] = None
    sentiment: Optional[dict] = None


class UserCreateRequest(BaseModel):
    email: str = Field(..., example="analyst@example.com")
    name: str = Field(..., example="Jane Smith")


class UserResponse(BaseModel):
    id: str
    email: str
    name: str
    api_key: str
    created_at: datetime

    class Config:
        from_attributes = True


# ── Background task helper ────────────────────────────────────────────────────

def run_analysis_background(job_id: str, file_path: str):
    """Run analysis in a background thread (sync fallback when Celery is unavailable)."""
    from src.models.database import SessionLocal
    from src.crew import run_analysis

    db = SessionLocal()
    try:
        job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
        if not job:
            return

        job.status = AnalysisStatus.PROCESSING
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        result = run_analysis(file_path)

        job.status = AnalysisStatus.COMPLETED
        job.completed_at = datetime.now(timezone.utc)
        job.report_markdown = result.get("report")
        job.metrics = result.get("metrics")
        job.sentiment = result.get("sentiment")
        job.extracted_data = result.get("extracted_data")
        db.commit()

    except Exception as e:
        job.status = AnalysisStatus.FAILED
        job.error_message = str(e)
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
    finally:
        db.close()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/api/v1/analyse", response_model=JobResponse, status_code=202, tags=["Analysis"])
async def submit_analysis(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF or TXT financial document"),
    db: Session = Depends(get_db),
):
    """
    Upload a financial document and queue it for AI analysis.
    Returns a job ID that can be polled for results.
    """
    # Validate file extension
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{ext}'. Allowed: {settings.allowed_extensions}",
        )

    # Validate file size
    content = await file.read()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.max_file_size_mb} MB",
        )

    # Save file
    job_id = str(uuid.uuid4())
    safe_filename = f"{job_id}{ext}"
    file_path = os.path.join(settings.upload_dir, safe_filename)
    with open(file_path, "wb") as f:
        f.write(content)

    # Create job record
    job = AnalysisJob(
        id=job_id,
        filename=file.filename or safe_filename,
        file_path=file_path,
        status=AnalysisStatus.PENDING,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # Try Celery first; fall back to FastAPI BackgroundTasks
    try:
        from src.worker import analyse_document_task
        task = analyse_document_task.delay(job_id, file_path)
        job.celery_task_id = task.id
        db.commit()
    except Exception:
        background_tasks.add_task(run_analysis_background, job_id, file_path)

    return job


@app.get("/api/v1/jobs/{job_id}", response_model=JobResultResponse, tags=["Analysis"])
async def get_job(job_id: str, db: Session = Depends(get_db)):
    """Get the status and results for a specific analysis job."""
    job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.get("/api/v1/jobs", response_model=list[JobResponse], tags=["Analysis"])
async def list_jobs(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = Query(None, description="Filter by status"),
    db: Session = Depends(get_db),
):
    """List all analysis jobs with optional status filter."""
    query = db.query(AnalysisJob)
    if status:
        try:
            status_enum = AnalysisStatus(status)
            query = query.filter(AnalysisJob.status == status_enum)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid status: '{status}'")
    jobs = query.order_by(AnalysisJob.created_at.desc()).offset(skip).limit(limit).all()
    return jobs


@app.delete("/api/v1/jobs/{job_id}", status_code=204, tags=["Analysis"])
async def delete_job(job_id: str, db: Session = Depends(get_db)):
    """Delete a job and clean up its uploaded file."""
    job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    # Clean up uploaded file
    if os.path.exists(job.file_path):
        os.remove(job.file_path)
    db.delete(job)
    db.commit()


@app.post("/api/v1/users", response_model=UserResponse, status_code=201, tags=["Users"])
async def create_user(payload: UserCreateRequest, db: Session = Depends(get_db)):
    """Create a new API user and generate their API key."""
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=409, detail="A user with this email already exists")
    user = User(
        email=payload.email,
        name=payload.name,
        api_key=secrets.token_urlsafe(32),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
