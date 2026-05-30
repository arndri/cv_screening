import json
import logging
import re
from typing import Any

import httpx

from app.config import get_settings


settings = get_settings()
logger = logging.getLogger(__name__)


CV_SCHEMA_HINT = {
    "full_name": "string or Unknown",
    "email": "string or null",
    "phone": "string or null",
    "current_role": "string or null",
    "years_experience": "number",
    "work_experience": [{"role": "string", "company": "string", "dates": "string", "summary": "string"}],
    "education": [{"degree": "string", "institution": "string", "year": "string"}],
    "skills": ["string"],
    "certifications": ["string"],
    "languages": ["string"],
    "summary": "short professional summary",
}

JD_SCHEMA_HINT = {
    "role_title": "string",
    "required_skills": ["string"],
    "preferred_skills": ["string"],
    "minimum_years_experience": "number",
    "required_education": ["string"],
    "certifications": ["string"],
    "hard_requirements": ["string"],
    "responsibilities": ["string"],
}


async def extract_candidate_profile(text: str) -> dict[str, Any]:
    prompt = (
        "Extract this CV into strict JSON. Do not invent facts. "
        f"Use this schema shape: {json.dumps(CV_SCHEMA_HINT)}\n\nCV TEXT:\n{text[:15000]}"
    )
    return await _json_task(prompt, fallback=_fallback_profile(text))


async def extract_job_requirements(title: str, description: str) -> dict[str, Any]:
    prompt = (
        "Extract this job description into strict JSON for CV matching. "
        f"Use this schema shape: {json.dumps(JD_SCHEMA_HINT)}\n\n"
        f"JOB TITLE: {title}\nDESCRIPTION:\n{description[:12000]}"
    )
    fallback = _fallback_requirements(title, description)
    return await _json_task(prompt, fallback=fallback)


async def holistic_score(profile: dict[str, Any], requirements: dict[str, Any]) -> dict[str, Any]:
    prompt = (
        "Explain a pre-computed deterministic candidate-job match. "
        "Do not invent new evidence and do not change the ranking. "
        "Return strict JSON with keys score, explanation, risks, rejection_reasons. "
        "Set score to the provided deterministic score if one is present; otherwise use 0. "
        "The explanation must not mention any numeric score, percentage, or '/100' value; "
        "describe strengths and gaps in words only.\n\n"
        f"JOB REQUIREMENTS AND SCORING INSTRUCTIONS:\n{json.dumps(requirements)}\n\n"
        f"CANDIDATE PROFILE AND PRE-COMPUTED EVIDENCE:\n{json.dumps(profile)}"
    )
    fallback = {
        "score": 60,
        "explanation": "LLM explanation unavailable; score estimated from structured matching.",
        "risks": [],
        "rejection_reasons": [],
    }
    result = await _json_task(prompt, fallback=fallback)
    result["score"] = _coerce_score(result.get("score", 60))
    return result


async def generate_interview_questions(candidate_context: dict[str, Any]) -> list[str]:
    prompt = (
        "Generate interview questions for a recruiter based only on the provided candidate evidence. "
        "Focus on confirming missing requirements, clarifying ambiguous experience, and probing role-critical skills. "
        "Return strict JSON with key questions as an array of 6 to 8 concise questions. "
        "Do not ask about protected attributes such as age, gender, religion, marital status, ethnicity, or health.\n\n"
        f"CANDIDATE CONTEXT:\n{json.dumps(candidate_context)}"
    )
    fallback = {
        "questions": [
            "Can you walk me through the most relevant project you handled for this role?",
            "Which required tools have you used in a professional project, and what did you produce with them?",
            "Can you clarify your exact responsibilities and employment type in each recent role?",
            "Which requirement from this role do you feel needs the most support or onboarding?",
            "Can you describe your experience coordinating with suppliers, project teams, or stakeholders?",
            "Can you provide an example of how you handled a project constraint or quality issue?",
        ]
    }
    result = await _json_task(prompt, fallback=fallback)
    questions = result.get("questions") or fallback["questions"]
    return [str(question).strip() for question in questions if str(question).strip()][:8]


async def generate_interview_invite(invite_context: dict[str, Any]) -> str:
    prompt = (
        "Generate a concise interview invitation message based only on the provided context. "
        "Return strict JSON with key message. "
        "If channel is whatsapp, write a friendly WhatsApp message. "
        "If channel is email, write a professional email with subject and body in the message string. "
        "Mention the role, candidate name, interview date/time, and that HR would like to discuss fit and clarify profile details. "
        "Do not invent company names or interviewer names.\n\n"
        f"INVITE CONTEXT:\n{json.dumps(invite_context)}"
    )
    fallback = {
        "message": (
            f"Hello {invite_context.get('candidate_name', 'Candidate')}, we would like to invite you for an interview "
            f"for the {invite_context.get('role_title', 'open role')} position on {invite_context.get('scheduled_at', 'the selected schedule')}. "
            "We would like to discuss your experience, skills, and a few profile details. Please confirm your availability."
        )
    }
    result = await _json_task(prompt, fallback=fallback)
    return str(result.get("message") or fallback["message"]).strip()


async def _json_task(prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
    try:
        content = await _chat_completion(prompt)
        result = _extract_json(content)
        result["_extraction_source"] = "llm"
        return result
    except Exception as exc:
        logger.exception("LLM JSON task failed; using fallback extractor")
        fallback["_extraction_source"] = "fallback"
        fallback["_llm_error"] = _safe_error(exc)
        return fallback


async def _chat_completion(prompt: str) -> str:
    provider = settings.primary_llm_provider.lower().strip()
    if provider == "deepseek":
        return await _openai_compatible(
            base_url="https://api.deepseek.com/chat/completions",
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            prompt=prompt,
            provider=provider,
        )
    return await _openai_compatible(
        base_url="https://api.openai.com/v1/chat/completions",
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        prompt=prompt,
        provider=provider,
    )


async def _openai_compatible(base_url: str, api_key: str, model: str, prompt: str, provider: str) -> str:
    if not api_key:
        raise RuntimeError("LLM API key is not configured")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You return valid JSON only. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if _supports_custom_temperature(provider, model):
        payload["temperature"] = 0.1
    if provider == "deepseek":
        payload["reasoning_effort"] = "high"
        payload["thinking"] = {"type": "enabled"}
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            base_url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        if response.is_error:
            raise RuntimeError(f"LLM API error {response.status_code}: {_safe_error(response.text)}")
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _extract_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _fallback_profile(text: str) -> dict[str, Any]:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(\+?\d[\d\s().-]{7,}\d)", text)
    skills = _keyword_hits(
        text,
        [
            "python",
            "sql",
            "excel",
            "power bi",
            "iso 9001",
            "spc",
            "fmea",
            "autocad",
            "maintenance",
            "production",
            "quality control",
            "lean",
            "six sigma",
        ],
    )
    return {
        "full_name": _fallback_name(text, email.group(0) if email else None),
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
        "current_role": None,
        "years_experience": _estimate_years(text),
        "work_experience": [],
        "education": [],
        "skills": skills,
        "certifications": [],
        "languages": [],
        "summary": text[:500],
    }


def _fallback_requirements(title: str, description: str) -> dict[str, Any]:
    skills = _keyword_hits(
        description,
        [
            "python",
            "sql",
            "excel",
            "power bi",
            "iso 9001",
            "spc",
            "fmea",
            "autocad",
            "maintenance",
            "production",
            "quality control",
            "lean",
            "six sigma",
        ],
    )
    return {
        "role_title": title,
        "required_skills": skills,
        "preferred_skills": [],
        "minimum_years_experience": _estimate_min_years(description),
        "required_education": [],
        "certifications": [],
        "hard_requirements": [],
        "responsibilities": [],
    }


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    lower = text.lower()
    return [keyword for keyword in keywords if keyword in lower]


def _fallback_name(text: str, email: str | None) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    blocked = {
        "summary",
        "ringkasan",
        "profile",
        "profil",
        "experience",
        "riwayat karier",
        "education",
        "pendidikan",
        "skills",
        "keahlian",
    }
    if email:
        local_part = email.split("@", 1)[0]
        email_name = re.sub(r"[^a-zA-Z ]+", " ", local_part).strip()
        if email_name:
            return " ".join(word.capitalize() for word in email_name.split())

    for line in lines[:8]:
        clean = re.sub(r"[^a-zA-Z .'-]", " ", line).strip()
        words = [word for word in clean.split() if word.lower() not in blocked]
        if 1 <= len(words) <= 4 and clean.lower() not in blocked:
            return " ".join(word.capitalize() for word in words)
    return "Unknown"


def _estimate_years(text: str) -> float:
    matches = [float(item) for item in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs|tahun)", text, re.I)]
    return max(matches) if matches else 0


def _estimate_min_years(text: str) -> float:
    matches = [float(item) for item in re.findall(r"(?:minimum|min|minimal)\s*(\d{1,2})", text, re.I)]
    if matches:
        return max(matches)
    return _estimate_years(text)


def _coerce_score(value: Any) -> float:
    try:
        return max(0.0, min(100.0, float(value)))
    except (TypeError, ValueError):
        return 60.0


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "sk-***", message)
    message = re.sub(r"Bearer\s+[A-Za-z0-9._-]+", "Bearer ***", message)
    return message[:500]


def _supports_custom_temperature(provider: str, model: str) -> bool:
    if provider == "deepseek":
        return False
    normalized = model.lower().strip()
    return not normalized.startswith("gpt-5")
