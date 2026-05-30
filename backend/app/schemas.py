from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class JobCreate(BaseModel):
    title: str = Field(min_length=2, max_length=255)
    description: str = Field(min_length=20)


class WeightsUpdate(BaseModel):
    semantic_skill_match: float = 0.40
    experience_relevance: float = 0.35
    education_fit: float = 0.15
    semantic_profile_match: float = 0.10


class JobOut(BaseModel):
    id: int
    title: str
    description: str
    requirements: dict[str, Any]
    weights: dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class CandidateOut(BaseModel):
    id: int
    job_id: int
    filename: str
    profile: dict[str, Any]
    scores: dict[str, Any]
    composite_score: float
    rank: int | None
    pass_hard_requirements: bool
    explanation: str
    rejection_reasons: list[Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class HealthOut(BaseModel):
    status: str
    database: str
    llm_provider: str
    llm_model: str
    openai_configured: bool
    deepseek_configured: bool


class LlmConfigOut(BaseModel):
    provider: str
    model: str
    openai_model: str
    deepseek_model: str
    openai_configured: bool
    deepseek_configured: bool


class LlmConfigUpdate(BaseModel):
    provider: str
    model: str | None = None


class InterviewQuestionsOut(BaseModel):
    candidate_id: int
    questions: list[str]


class InterviewInviteCreate(BaseModel):
    channel: str
    scheduled_at: str


class InterviewInviteOut(BaseModel):
    candidate_id: int
    channel: str
    contact: str | None
    scheduled_at: str
    message: str


class PortalSourceOut(BaseModel):
    name: str
    status: str
    description: str


class PortalStubOut(BaseModel):
    status: str
    message: str
    sources: list[PortalSourceOut]
