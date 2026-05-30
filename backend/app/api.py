import csv
import shutil
from io import StringIO
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import Candidate, Job
from app.schemas import CandidateOut, HealthOut, InterviewInviteCreate, InterviewInviteOut, InterviewQuestionsOut, JobCreate, JobOut, LlmConfigOut, LlmConfigUpdate, PortalStubOut, WeightsUpdate
from app.services.document_parser import SUPPORTED_EXTENSIONS, extract_text
from app.services.llm import extract_candidate_profile, extract_job_requirements, generate_interview_invite, generate_interview_questions
from app.services.scoring import DEFAULT_WEIGHTS, score_candidate


router = APIRouter()
settings = get_settings()


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)) -> HealthOut:
    db.execute(text("select 1"))
    return HealthOut(
        status="ok",
        database="ok",
        llm_provider=settings.primary_llm_provider,
        llm_model=_active_llm_model(),
        openai_configured=bool(settings.openai_api_key),
        deepseek_configured=bool(settings.deepseek_api_key),
    )


@router.get("/llm-config", response_model=LlmConfigOut)
def get_llm_config() -> LlmConfigOut:
    return LlmConfigOut(
        provider=settings.primary_llm_provider,
        model=_active_llm_model(),
        openai_model=settings.openai_model,
        deepseek_model=settings.deepseek_model,
        openai_configured=bool(settings.openai_api_key),
        deepseek_configured=bool(settings.deepseek_api_key),
    )


@router.patch("/llm-config", response_model=LlmConfigOut)
def update_llm_config(payload: LlmConfigUpdate) -> LlmConfigOut:
    provider = payload.provider.lower().strip()
    if provider not in {"openai", "deepseek"}:
        raise HTTPException(status_code=400, detail="Provider must be openai or deepseek")
    if provider == "openai" and not settings.openai_api_key:
        raise HTTPException(status_code=400, detail="OpenAI API key is not configured")
    if provider == "deepseek" and not settings.deepseek_api_key:
        raise HTTPException(status_code=400, detail="DeepSeek API key is not configured")

    settings.primary_llm_provider = provider
    if payload.model:
        model = payload.model.strip()
        if provider == "openai":
            settings.openai_model = model
        else:
            settings.deepseek_model = model
    return get_llm_config()


@router.post("/jobs", response_model=JobOut)
async def create_job(payload: JobCreate, db: Session = Depends(get_db)) -> Job:
    requirements = await extract_job_requirements(payload.title, payload.description)
    job = Job(
        title=payload.title,
        description=payload.description,
        requirements=requirements,
        weights=DEFAULT_WEIGHTS,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(db: Session = Depends(get_db)) -> list[Job]:
    return db.query(Job).order_by(Job.created_at.desc()).all()


@router.get("/portal-sources", response_model=PortalStubOut)
def portal_sources() -> PortalStubOut:
    return PortalStubOut(
        status="stubbed",
        message="Portal scraping is represented as a PoC stub. Production integration would use Playwright/Selenium with portal-specific permissions and rate limits.",
        sources=[
            {"name": "JobStreet", "status": "planned", "description": "Search by role and location, collect applicant CV attachments where permitted."},
            {"name": "LinkedIn", "status": "planned", "description": "Requires official integration or recruiter export workflow due platform restrictions."},
            {"name": "Glints", "status": "planned", "description": "Candidate intake source for junior and mid-level roles."},
            {"name": "Manual/Batch Upload", "status": "active", "description": "Current PoC supports batch processing from cv_sample and direct CV uploads."},
        ],
    )


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, db: Session = Depends(get_db)) -> Job:
    return _get_job(db, job_id)


@router.delete("/jobs/{job_id}")
def delete_job(job_id: int, db: Session = Depends(get_db)) -> dict[str, int | str]:
    job = _get_job(db, job_id)
    candidate_count = db.query(Candidate).filter(Candidate.job_id == job.id).count()
    db.delete(job)
    db.commit()
    removed_files = _clear_uploads_for_job(job.id)
    return {
        "status": "ok",
        "deleted_job_id": job_id,
        "deleted_candidates": candidate_count,
        "removed_upload_files": removed_files,
    }


@router.patch("/jobs/{job_id}/weights", response_model=JobOut)
async def update_weights(job_id: int, payload: WeightsUpdate, db: Session = Depends(get_db)) -> Job:
    job = _get_job(db, job_id)
    job.weights = payload.model_dump()
    for candidate in job.candidates:
        result = await score_candidate(candidate.profile, job.requirements, job.weights)
        _apply_score(candidate, result)
    _rerank(job.candidates)
    db.commit()
    db.refresh(job)
    return job


@router.post("/jobs/{job_id}/cvs", response_model=list[CandidateOut])
async def upload_cvs(
    job_id: int,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> list[Candidate]:
    job = _get_job(db, job_id)
    upload_root = Path(settings.upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    saved: list[Candidate] = []

    for file in files:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")

        path = upload_root / f"job_{job.id}_{file.filename}"
        with path.open("wb") as output:
            shutil.copyfileobj(file.file, output)

        raw_text = extract_text(path)
        if not raw_text:
            raise HTTPException(status_code=400, detail=f"No extractable text found in {file.filename}")

        candidate = await _process_cv_path(job, path, raw_text, file.filename or path.name)
        db.add(candidate)
        saved.append(candidate)

    db.flush()
    all_candidates = db.query(Candidate).filter(Candidate.job_id == job.id).all()
    _rerank(all_candidates)
    db.commit()
    for candidate in saved:
        db.refresh(candidate)
    return saved


@router.post("/jobs/{job_id}/batch/cv-sample", response_model=list[CandidateOut])
async def process_cv_sample_folder(job_id: int, db: Session = Depends(get_db)) -> list[Candidate]:
    job = _get_job(db, job_id)
    sample_root = Path("cv_sample")
    if not sample_root.exists():
        raise HTTPException(status_code=404, detail="cv_sample folder not found")

    paths = sorted(path for path in sample_root.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)
    paths = [path for path in paths if path.name.lower() != "vacancy.pdf"]
    if not paths:
        raise HTTPException(status_code=404, detail="No supported CV files found in cv_sample")

    saved: list[Candidate] = []
    for path in paths:
        raw_text = extract_text(path)
        if not raw_text:
            continue
        candidate = await _process_cv_path(job, path, raw_text, path.name)
        db.add(candidate)
        saved.append(candidate)

    db.flush()
    all_candidates = db.query(Candidate).filter(Candidate.job_id == job.id).all()
    _rerank(all_candidates)
    db.commit()
    for candidate in saved:
        db.refresh(candidate)
    return saved


@router.get("/jobs/{job_id}/candidates", response_model=list[CandidateOut])
def list_candidates(job_id: int, db: Session = Depends(get_db)) -> list[Candidate]:
    _get_job(db, job_id)
    return (
        db.query(Candidate)
        .filter(Candidate.job_id == job_id)
        .order_by(Candidate.rank.asc().nullslast(), Candidate.composite_score.desc())
        .all()
    )


@router.delete("/candidates")
def reset_candidates(db: Session = Depends(get_db)) -> dict[str, int | str]:
    deleted = db.query(Candidate).delete(synchronize_session=False)
    db.commit()
    removed_files = _clear_uploads()
    return {
        "status": "ok",
        "deleted_candidates": deleted,
        "removed_upload_files": removed_files,
    }


@router.get("/candidates/{candidate_id}", response_model=CandidateOut)
def get_candidate(candidate_id: int, db: Session = Depends(get_db)) -> Candidate:
    candidate = db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return candidate


@router.post("/candidates/{candidate_id}/interview-questions", response_model=InterviewQuestionsOut)
async def create_interview_questions(candidate_id: int, db: Session = Depends(get_db)) -> InterviewQuestionsOut:
    candidate = db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")
    context = {
        "job": {
            "title": candidate.job.title,
            "requirements": candidate.job.requirements,
        },
        "candidate": {
            "filename": candidate.filename,
            "profile": candidate.profile,
            "scores": candidate.scores,
            "composite_score": candidate.composite_score,
            "status": (candidate.scores or {}).get("status"),
            "explanation": candidate.explanation,
            "rejection_or_review_reasons": candidate.rejection_reasons,
        },
    }
    questions = await generate_interview_questions(context)
    return InterviewQuestionsOut(candidate_id=candidate.id, questions=questions)


@router.post("/candidates/{candidate_id}/interview-invite", response_model=InterviewInviteOut)
async def create_interview_invite(
    candidate_id: int,
    payload: InterviewInviteCreate,
    db: Session = Depends(get_db),
) -> InterviewInviteOut:
    candidate = db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")
    channel = payload.channel.lower().strip()
    if channel not in {"whatsapp", "email"}:
        raise HTTPException(status_code=400, detail="Channel must be whatsapp or email")

    profile = candidate.profile or {}
    contact = profile.get("phone") if channel == "whatsapp" else profile.get("email")
    context = {
        "channel": channel,
        "contact": contact,
        "scheduled_at": payload.scheduled_at,
        "candidate_name": profile.get("full_name") or "Candidate",
        "role_title": candidate.job.title,
        "candidate_summary": {
            "current_role": profile.get("current_role"),
            "skills": profile.get("skills") or [],
            "scores": candidate.scores,
            "review_reasons": candidate.rejection_reasons,
        },
    }
    message = await generate_interview_invite(context)
    return InterviewInviteOut(
        candidate_id=candidate.id,
        channel=channel,
        contact=contact,
        scheduled_at=payload.scheduled_at,
        message=message,
    )


@router.get("/jobs/{job_id}/export")
def export_candidates(job_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    candidates = list_candidates(job_id, db)
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "rank",
            "filename",
            "name",
            "score",
            "status",
            "passed",
            "skill_score",
            "technical_skill_score",
            "non_technical_skill_score",
            "technical_required_coverage",
            "non_technical_required_coverage",
            "experience_score",
            "education_score",
            "semantic_profile_score",
            "required_skill_coverage",
            "missing_required_skills",
            "missing_required_technical_skills",
            "missing_required_non_technical_skills",
            "candidate_years_experience",
            "reported_years_experience",
            "experience_calculation_confidence",
            "minimum_years_experience",
            "role_relevance",
            "domain_relevance",
            "score_cap",
            "top_skills",
            "explanation",
            "rejection_reasons",
        ]
    )
    for candidate in candidates:
        profile = candidate.profile or {}
        scores = candidate.scores or {}
        writer.writerow(
            [
                candidate.rank,
                candidate.filename,
                profile.get("full_name") or "Unknown",
                candidate.composite_score,
                scores.get("status", "pass" if candidate.pass_hard_requirements else "fail"),
                candidate.pass_hard_requirements,
                scores.get("semantic_skill_match", ""),
                scores.get("technical_skill_score", ""),
                scores.get("non_technical_skill_score", ""),
                scores.get("technical_required_coverage", ""),
                scores.get("non_technical_required_coverage", ""),
                scores.get("experience_relevance", ""),
                scores.get("education_fit", ""),
                scores.get("semantic_profile_match", ""),
                scores.get("required_skill_coverage", ""),
                ", ".join(scores.get("missing_required_skills") or []),
                ", ".join(scores.get("missing_required_technical_skills") or []),
                ", ".join(scores.get("missing_required_non_technical_skills") or []),
                scores.get("candidate_years_experience", ""),
                scores.get("reported_years_experience", ""),
                scores.get("experience_calculation_confidence", ""),
                scores.get("minimum_years_experience", ""),
                scores.get("role_relevance", ""),
                scores.get("domain_relevance", ""),
                scores.get("score_cap", ""),
                ", ".join(profile.get("skills") or []),
                candidate.explanation,
                "; ".join(str(item) for item in (candidate.rejection_reasons or [])),
            ]
        )
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=job_{job_id}_candidates.csv"},
    )


def _get_job(db: Session, job_id: int) -> Job:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _apply_score(candidate: Candidate, result: dict) -> None:
    candidate.scores = result["scores"]
    candidate.composite_score = result["composite_score"]
    candidate.pass_hard_requirements = result["pass_hard_requirements"]
    candidate.explanation = result["explanation"]
    candidate.rejection_reasons = result["rejection_reasons"]


async def _process_cv_path(job: Job, path: Path, raw_text: str, filename: str) -> Candidate:
    profile = await extract_candidate_profile(raw_text)
    result = await score_candidate(profile, job.requirements, job.weights)
    candidate = Candidate(
        job_id=job.id,
        filename=filename,
        raw_text=raw_text,
        profile=profile,
    )
    _apply_score(candidate, result)
    return candidate


def _rerank(candidates: list[Candidate]) -> None:
    ranked = sorted(candidates, key=lambda item: item.composite_score, reverse=True)
    for index, candidate in enumerate(ranked, start=1):
        candidate.rank = index


def _clear_uploads() -> int:
    upload_root = Path(settings.upload_dir)
    if not upload_root.exists():
        return 0
    removed = 0
    for path in upload_root.glob("*"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def _clear_uploads_for_job(job_id: int) -> int:
    upload_root = Path(settings.upload_dir)
    if not upload_root.exists():
        return 0
    removed = 0
    for path in upload_root.glob(f"job_{job_id}_*"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def _active_llm_model() -> str:
    if settings.primary_llm_provider.lower().strip() == "deepseek":
        return settings.deepseek_model
    return settings.openai_model
