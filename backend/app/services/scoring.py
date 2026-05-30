import re
from datetime import date
from typing import Any

from app.services.llm import holistic_score
from app.services.semantic import semantic_similarity


DEFAULT_WEIGHTS = {
    "semantic_skill_match": 0.40,
    "experience_relevance": 0.35,
    "education_fit": 0.15,
    "semantic_profile_match": 0.10,
}

SKILL_ALIASES = {
    "autocad": {"autocad", "auto cad", "autodesk autocad"},
    "revit": {"revit", "revit architecture", "autodesk revit"},
    "sketchup": {"sketchup", "sketch up", "3d sketchup", "skechup"},
    "lumion": {"lumion"},
    "enscape": {"enscape", "enscape 3d"},
    "v-ray": {"vray", "v-ray", "v ray"},
    "photoshop": {"photoshop", "adobe photoshop"},
    "illustrator": {"illustrator", "adobe illustrator"},
    "building codes": {"building code", "building codes", "regulatory standards", "local building codes"},
    "site supervision": {"site supervision", "site supervisor", "construction supervision"},
    "architectural drafting": {"architectural drafting", "technical drawing", "drafter", "drafting"},
    "3d modeling": {"3d modeling", "3d modelling", "space modeling", "space modelling", "work models", "modelling for space"},
    "visualization": {"visualization", "visualisation", "creative visualization", "creative design", "project visualization", "rendering"},
    "conceptual design": {"conceptual design", "conceptual design development", "creation and development of conceptual designs"},
    "design and build": {"design and build", "design-build"},
    "material specification": {"material specification", "material and finish specification", "finish specification", "specs of interior materials"},
    "procurement coordination": {"procurement", "supplier coordination", "source and procure", "working with suppliers"},
    "project planning": {"project planning", "project planning and implementation", "plan implement monitor projects"},
    "project monitoring": {"project monitoring", "project monitoring and delivery coordination", "project delivery", "finish timelines"},
    "interior design": {"interior design", "interior designer"},
    "construction management": {"construction management"},
    "quality control": {"quality control", "qc"},
    "iso 9001": {"iso9001", "iso 9001"},
    "spc": {"spc", "statistical process control"},
    "fmea": {"fmea"},
    "communication": {"communication", "presentation", "presentation skills", "public speaking", "interpersonal skills", "good interpersonal"},
    "problem solving": {"problem solving", "problem-solving"},
    "attention to detail": {"attention to detail", "detail oriented", "precision"},
    "teamwork": {"teamwork", "team work", "collaboration"},
    "critical thinking": {"critical thinking"},
    "time management": {"time management"},
    "learner mindset": {"continuous learning", "learner", "fast learner"},
}

NON_TECHNICAL_SKILLS = {
    "communication",
    "problem solving",
    "attention to detail",
    "teamwork",
    "critical thinking",
    "time management",
    "learner mindset",
}

TECHNICAL_SKILL_ANCHOR = (
    "technical hard skills software tools domain expertise engineering methods "
    "architecture drafting CAD BIM Revit AutoCAD SketchUp modeling rendering "
    "construction site supervision quality control standards procedures analysis"
)

NON_TECHNICAL_SKILL_ANCHOR = (
    "soft skills interpersonal behavior communication collaboration teamwork "
    "leadership problem solving critical thinking attention to detail time management "
    "adaptability resilience presentation stakeholder coordination client communication"
)

CORE_TECHNICAL_REQUIREMENTS = {
    "autocad",
    "revit",
    "sketchup",
    "architectural drafting",
    "3d modeling",
}

SKILL_GRAPH = {
    "autocad": {"cad", "technical drawing", "architectural drafting", "drafting", "shop drawing", "as-built drawing"},
    "revit": {"bim", "building information modeling", "revit architecture"},
    "sketchup": {"3d modeling", "space modeling", "concept modeling"},
    "lumion": {"rendering", "architectural visualization", "3d visualization"},
    "enscape": {"rendering", "architectural visualization", "3d visualization"},
    "v-ray": {"rendering", "architectural visualization", "3d visualization"},
    "building codes": {"regulatory standards", "code compliance", "local building codes"},
    "site supervision": {"construction supervision", "project monitoring", "site coordination"},
    "architectural drafting": {"technical drawing", "shop drawing", "as-built drawing", "drafting"},
    "construction management": {"project management", "project delivery", "timeline management"},
    "interior design": {"space planning", "material selection", "finish selection"},
    "3d modeling": {"sketchup", "space modeling", "concept modeling"},
    "visualization": {"lumion", "enscape", "v-ray", "rendering", "3d visualization"},
    "conceptual design": {"design development", "creative design", "space planning"},
    "material specification": {"finish selection", "interior materials", "material selection"},
    "procurement coordination": {"supplier coordination", "source and procure"},
    "project planning": {"project monitoring", "project management", "timeline management"},
    "project monitoring": {"project planning", "project delivery", "timeline management"},
}

ROLE_ALIASES = {
    "architect": {"architect", "junior architect", "architectural designer", "freelance architect"},
    "drafter": {"drafter", "draftsman", "architectural drafting"},
    "interior designer": {"interior designer", "interior design"},
    "site supervisor": {"site supervisor", "site supervision"},
    "qc engineer": {"qc engineer", "quality control engineer"},
}

EDUCATION_ALIASES = {
    "architecture": {"architecture", "arsitektur", "architectural"},
    "interior design": {"interior design"},
    "engineering": {"engineering", "engineer", "teknik"},
    "bachelor": {"bachelor", "b.sc", "bsc", "s1", "sarjana"},
    "diploma": {"diploma", "d3"},
}


async def score_candidate(profile: dict[str, Any], requirements: dict[str, Any], weights: dict[str, Any]) -> dict[str, Any]:
    normalized_weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    skill_score, skill_diagnostics = _skill_score(profile, requirements)
    experience_score, experience_diagnostics, hard_reasons = _experience_score(profile, requirements)
    education_score = _education_score(profile, requirements)
    semantic_profile_score = _semantic_profile_score(profile, requirements)

    scores: dict[str, Any] = {
        "semantic_skill_match": round(skill_score, 2),
        "experience_relevance": round(experience_score, 2),
        "education_fit": round(education_score, 2),
        "semantic_profile_match": round(semantic_profile_score, 2),
        "llm_holistic": None,
        "required_skill_coverage": round(skill_diagnostics["required_skill_coverage"] * 100, 2),
        "technical_skill_score": round(skill_diagnostics["technical_skill_score"], 2),
        "non_technical_skill_score": round(skill_diagnostics["non_technical_skill_score"], 2),
        "technical_required_coverage": round(skill_diagnostics["technical_required_coverage"] * 100, 2),
        "non_technical_required_coverage": round(skill_diagnostics["non_technical_required_coverage"] * 100, 2),
        "missing_required_skills": skill_diagnostics["missing_required_skills"],
        "missing_required_technical_skills": skill_diagnostics["missing_required_technical_skills"],
        "missing_required_non_technical_skills": skill_diagnostics["missing_required_non_technical_skills"],
        "evidence_paths": skill_diagnostics["evidence_paths"],
        "candidate_years_experience": round(experience_diagnostics["candidate_years"], 2),
        "reported_years_experience": round(experience_diagnostics["reported_years"], 2),
        "experience_calculation_confidence": round(experience_diagnostics["experience_confidence"] * 100, 2),
        "minimum_years_experience": round(experience_diagnostics["minimum_years"], 2),
        "role_relevance": round(experience_diagnostics["role_score"], 2),
        "domain_relevance": round(experience_diagnostics["domain_score"], 2),
        "relevant_years_score": round(experience_diagnostics["relevant_years_score"], 2),
    }
    composite = sum(scores[key] * float(normalized_weights[key]) for key in DEFAULT_WEIGHTS)

    rejection_reasons = hard_reasons
    status, cap, status_reasons = _candidate_status(skill_diagnostics, rejection_reasons)
    if cap is not None:
        composite = min(composite, cap)

    scores["status"] = status
    scores["score_cap"] = cap
    pass_hard_requirements = status == "pass"

    explanation_payload = {
        "score": round(composite, 2),
        "explanation": _template_explanation(scores, status),
        "risks": [],
        "rejection_reasons": rejection_reasons,
    }
    grounded = await holistic_score(
        _explanation_profile(profile, scores, skill_diagnostics, experience_diagnostics),
        _explanation_requirements(requirements),
    )

    return {
        "scores": scores,
        "composite_score": round(composite, 2),
        "pass_hard_requirements": pass_hard_requirements,
        "explanation": _clean_explanation(grounded.get("explanation") or explanation_payload["explanation"]),
        "rejection_reasons": status_reasons + rejection_reasons,
    }


def _skill_score(profile: dict[str, Any], requirements: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    candidate = _normalize_terms(profile.get("skills") or [], SKILL_ALIASES)
    candidate += _normalize_terms([profile.get("summary") or "", profile.get("work_experience") or []], SKILL_ALIASES)
    candidate = sorted(set(candidate))
    required = _normalize_terms(requirements.get("required_skills") or [], SKILL_ALIASES)
    preferred = _normalize_terms(requirements.get("preferred_skills") or [], SKILL_ALIASES)
    if not required and not preferred:
        diagnostics = _skill_diagnostics(70.0, 70.0, 1.0, 1.0, [], [])
        return 70.0, diagnostics

    technical_required, nontechnical_required = _split_skill_terms(required)
    technical_preferred, nontechnical_preferred = _split_skill_terms(preferred)
    expanded_candidate = _expand_terms(candidate)

    technical_score, technical_required_coverage = _category_skill_score(
        expanded_candidate,
        technical_required,
        technical_preferred,
    )
    nontechnical_score, nontechnical_required_coverage = _category_skill_score(
        candidate,
        nontechnical_required,
        nontechnical_preferred,
    )
    technical_weight = 0.82 if technical_required or technical_preferred else 0.0
    nontechnical_weight = 0.18 if nontechnical_required or nontechnical_preferred else 0.0
    if technical_weight and not nontechnical_weight:
        technical_weight = 1.0
    if nontechnical_weight and not technical_weight:
        nontechnical_weight = 1.0

    score = (technical_score * technical_weight) + (nontechnical_score * nontechnical_weight)
    missing_technical = _missing_terms(expanded_candidate, technical_required)
    missing_nontechnical = _missing_terms(candidate, nontechnical_required)
    required_coverage = _coverage(expanded_candidate + candidate, required)
    diagnostics = _skill_diagnostics(
        technical_score,
        nontechnical_score,
        technical_required_coverage,
        nontechnical_required_coverage,
        missing_technical,
        missing_nontechnical,
        required_coverage,
        _evidence_paths(candidate, required),
    )
    return min(100.0, score), diagnostics


def _experience_score(profile: dict[str, Any], requirements: dict[str, Any]) -> tuple[float, dict[str, float], list[str]]:
    reported_years = _number(profile.get("years_experience"))
    candidate_years, experience_confidence = _adjusted_experience_years(profile)
    candidate_years = candidate_years or reported_years
    minimum_years = _number(requirements.get("minimum_years_experience"))
    reasons: list[str] = []
    if minimum_years and candidate_years < minimum_years:
        reasons.append(f"Experience below hard requirement: {candidate_years:g} years vs {minimum_years:g} required.")

    years_score = _years_score(candidate_years, minimum_years)
    role_score = _role_score(profile, requirements)
    domain_score = _domain_experience_score(profile, requirements)

    relevance = max(role_score, domain_score) / 100
    relevant_years_score = years_score * (0.45 + (0.55 * relevance))
    score = (relevant_years_score * 0.72) + (role_score * 0.14) + (domain_score * 0.14)
    diagnostics = {
        "candidate_years": candidate_years,
        "reported_years": reported_years,
        "experience_confidence": experience_confidence,
        "minimum_years": minimum_years,
        "years_score": years_score,
        "role_score": role_score,
        "domain_score": domain_score,
        "relevant_years_score": relevant_years_score,
    }
    return min(100.0, score), diagnostics, reasons


def _education_score(profile: dict[str, Any], requirements: dict[str, Any]) -> float:
    required = requirements.get("required_education") or []
    if not required:
        return 75.0
    candidate_terms = _normalize_terms(profile.get("education") or [], EDUCATION_ALIASES)
    required_terms = _normalize_terms(required, EDUCATION_ALIASES)
    if not candidate_terms:
        return 10.0

    coverage = _coverage(candidate_terms, required_terms)
    similarity = semantic_similarity(" ".join(candidate_terms), " ".join(required_terms))
    field_bonus = 20 if {"architecture", "interior design", "engineering"} & set(candidate_terms) & set(required_terms) else 0
    degree_bonus = 15 if {"bachelor", "diploma"} & set(candidate_terms) & set(required_terms) else 0
    return min(100.0, (coverage * 55) + (similarity * 20) + field_bonus + degree_bonus)


def _normalize_terms(items: list[Any], aliases: dict[str, set[str]]) -> list[str]:
    normalized: set[str] = set()
    for item in items:
        text = _flatten_text(item)
        lowered = text.lower()
        matched = False
        for canonical, variants in aliases.items():
            if any(variant in lowered for variant in variants):
                normalized.add(canonical)
                matched = True
        if not matched:
            cleaned = " ".join(lowered.replace("/", " ").replace("_", " ").split())
            if cleaned:
                normalized.add(cleaned)
    return sorted(normalized)


def _flatten_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value)
    return str(value)


def _coverage(candidate_terms: list[str], required_terms: list[str]) -> float:
    if not required_terms:
        return 0.0
    candidate = set(candidate_terms)
    exact = 0
    fuzzy = 0
    for required_term in set(required_terms):
        if required_term in candidate:
            exact += 1
        elif any(required_term in candidate_term or candidate_term in required_term for candidate_term in candidate):
            fuzzy += 1
    return min(1.0, (exact + fuzzy * 0.75) / len(set(required_terms)))


def _missing_terms(candidate_terms: list[str], required_terms: list[str]) -> list[str]:
    missing: list[str] = []
    for required_term in required_terms:
        if required_term in candidate_terms:
            continue
        if any(required_term in candidate_term or candidate_term in required_term for candidate_term in candidate_terms):
            continue
        missing.append(required_term)
    return missing


def _split_skill_terms(terms: list[str]) -> tuple[list[str], list[str]]:
    technical: list[str] = []
    nontechnical: list[str] = []
    for term in terms:
        if _classify_skill_type(term) == "nontechnical":
            nontechnical.append(term)
        else:
            technical.append(term)
    return technical, nontechnical


def _classify_skill_type(term: str) -> str:
    normalized = term.strip().lower()
    if not normalized:
        return "technical"
    if normalized in NON_TECHNICAL_SKILLS:
        return "nontechnical"
    if normalized in SKILL_GRAPH or normalized in CORE_TECHNICAL_REQUIREMENTS:
        return "technical"
    if _looks_technical(normalized):
        return "technical"

    technical_similarity = semantic_similarity(normalized, TECHNICAL_SKILL_ANCHOR)
    nontechnical_similarity = semantic_similarity(normalized, NON_TECHNICAL_SKILL_ANCHOR)
    if max(technical_similarity, nontechnical_similarity) >= 0.18:
        if nontechnical_similarity > technical_similarity + 0.04:
            return "nontechnical"
        if technical_similarity >= nontechnical_similarity:
            return "technical"

    return "nontechnical" if _looks_nontechnical(normalized) else "technical"


def _looks_technical(term: str) -> bool:
    lowered = term.lower()
    technical_markers = [
        "autocad",
        "cad",
        "revit",
        "bim",
        "sketchup",
        "lumion",
        "enscape",
        "v-ray",
        "vray",
        "draft",
        "drawing",
        "model",
        "render",
        "visualization",
        "architecture",
        "interior design",
        "construction",
        "site",
        "building code",
        "regulatory",
        "quality control",
        "iso",
        "spc",
        "fmea",
    ]
    return any(marker in lowered for marker in technical_markers)


def _looks_nontechnical(term: str) -> bool:
    lowered = term.lower()
    soft_markers = [
        "communication",
        "teamwork",
        "collaboration",
        "problem",
        "attention",
        "detail",
        "critical",
        "time management",
        "public speaking",
        "presentation",
        "leadership",
        "management",
        "stakeholder",
        "client",
        "coordination",
        "adaptability",
        "adaptable",
        "learner",
        "resilient",
        "visionary",
        "insightful",
    ]
    return any(marker in lowered for marker in soft_markers)


def _category_skill_score(candidate: list[str], required: list[str], preferred: list[str]) -> tuple[float, float]:
    if not required and not preferred:
        return 70.0, 1.0

    required_coverage = _coverage(candidate, required)
    preferred_coverage = _coverage(candidate, preferred)
    candidate_text = " ".join(candidate)
    required_text = " ".join(required)
    preferred_text = " ".join(preferred)
    required_similarity = semantic_similarity(candidate_text, required_text) if required_text else 0
    preferred_similarity = semantic_similarity(candidate_text, preferred_text) if preferred_text else required_similarity

    if required:
        score = (
            (required_coverage * 78)
            + (preferred_coverage * 10)
            + (required_similarity * 9)
            + (preferred_similarity * 3)
        )
    else:
        score = (preferred_coverage * 82) + (preferred_similarity * 18)
    return min(100.0, score), required_coverage


def _skill_diagnostics(
    technical_score: float,
    nontechnical_score: float,
    technical_required_coverage: float,
    nontechnical_required_coverage: float,
    missing_technical: list[str],
    missing_nontechnical: list[str],
    required_coverage: float | None = None,
    evidence_paths: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    if required_coverage is None:
        required_coverage = min(technical_required_coverage, nontechnical_required_coverage)
    missing_required = missing_technical + missing_nontechnical
    return {
        "technical_skill_score": technical_score,
        "non_technical_skill_score": nontechnical_score,
        "technical_required_coverage": technical_required_coverage,
        "non_technical_required_coverage": nontechnical_required_coverage,
        "required_skill_coverage": required_coverage,
        "missing_required_skills": missing_required,
        "missing_required_technical_skills": missing_technical,
        "missing_required_non_technical_skills": missing_nontechnical,
        "evidence_paths": evidence_paths or [],
    }


def _evidence_paths(candidate_terms: list[str], required_terms: list[str]) -> list[dict[str, str]]:
    paths: list[dict[str, str]] = []
    expanded_by_source = {term: _expand_terms([term]) for term in candidate_terms}
    for required_term in required_terms:
        for candidate_term, expanded_terms in expanded_by_source.items():
            if required_term == candidate_term:
                paths.append({
                    "requirement": required_term,
                    "matched_by": candidate_term,
                    "match_type": "exact",
                    "path": f"{candidate_term}",
                })
                break
            if required_term in expanded_terms:
                paths.append({
                    "requirement": required_term,
                    "matched_by": candidate_term,
                    "match_type": "skill_graph",
                    "path": f"{candidate_term} -> {required_term}",
                })
                break
    return paths


def _years_score(candidate_years: float, minimum_years: float) -> float:
    if not minimum_years:
        if candidate_years >= 5:
            return 95.0
        if candidate_years >= 2:
            return 80.0
        return 60.0 if candidate_years > 0 else 40.0
    ratio = candidate_years / minimum_years if minimum_years else 0
    if ratio < 1:
        return max(0.0, ratio * 68)
    if ratio >= 3:
        return 100.0
    if ratio >= 2:
        return 90.0 + min(10.0, (ratio - 2) * 10)
    return 72.0 + ((ratio - 1) * 18)


def _role_score(profile: dict[str, Any], requirements: dict[str, Any]) -> float:
    candidate_roles = _normalize_terms(
        [
            profile.get("current_role") or "",
            profile.get("summary") or "",
            profile.get("work_experience") or [],
        ],
        ROLE_ALIASES,
    )
    required_roles = _normalize_terms([requirements.get("role_title") or ""], ROLE_ALIASES)
    coverage = _coverage(candidate_roles, required_roles)
    similarity = semantic_similarity(" ".join(candidate_roles), " ".join(required_roles))
    return min(100.0, (coverage * 78) + (similarity * 22))


def _domain_experience_score(profile: dict[str, Any], requirements: dict[str, Any]) -> float:
    candidate_text = _flatten_text(
        [
            profile.get("current_role") or "",
            profile.get("summary") or "",
            profile.get("work_experience") or [],
            profile.get("skills") or [],
        ]
    )
    requirement_text = _flatten_text(
        [
            requirements.get("role_title") or "",
            requirements.get("responsibilities") or [],
            requirements.get("required_skills") or [],
            requirements.get("preferred_skills") or [],
        ]
    )
    return min(100.0, semantic_similarity(candidate_text, requirement_text) * 100)


def _semantic_profile_score(profile: dict[str, Any], requirements: dict[str, Any]) -> float:
    profile_text = _flatten_text(
        [
            profile.get("current_role") or "",
            profile.get("summary") or "",
            profile.get("work_experience") or [],
            profile.get("education") or [],
            profile.get("skills") or [],
        ]
    )
    requirement_text = _flatten_text(
        [
            requirements.get("role_title") or "",
            requirements.get("required_skills") or [],
            requirements.get("preferred_skills") or [],
            requirements.get("responsibilities") or [],
            requirements.get("required_education") or [],
        ]
    )
    return min(100.0, semantic_similarity(profile_text, requirement_text) * 100)


def _expand_terms(terms: list[str]) -> list[str]:
    expanded = set(terms)
    for term in terms:
        expanded.update(SKILL_GRAPH.get(term, set()))
    return sorted(expanded)


def _adjusted_experience_years(profile: dict[str, Any]) -> tuple[float, float]:
    entries = profile.get("work_experience") or []
    if not isinstance(entries, list) or not entries:
        return 0.0, 0.0

    weighted_ranges: list[tuple[date, date, float]] = []
    dated_entries = 0
    for entry in entries:
        text = _flatten_text(entry)
        start, end = _parse_date_range(text)
        if not start or not end or end < start:
            continue
        dated_entries += 1
        weight = _experience_type_weight(text)
        weighted_ranges.append((start, end, weight))

    if not weighted_ranges:
        return 0.0, 0.0

    weighted_months = _weighted_non_overlapping_months(weighted_ranges)
    confidence = min(1.0, dated_entries / max(1, len(entries)))
    return round(weighted_months / 12, 2), confidence


def _weighted_non_overlapping_months(ranges: list[tuple[date, date, float]]) -> float:
    month_weights: dict[tuple[int, int], float] = {}
    for start, end, weight in ranges:
        year = start.year
        month = start.month
        while (year, month) <= (end.year, end.month):
            key = (year, month)
            month_weights[key] = max(month_weights.get(key, 0.0), weight)
            month += 1
            if month > 12:
                month = 1
                year += 1
    return sum(month_weights.values())


def _experience_type_weight(text: str) -> float:
    lowered = text.lower()
    if "intern" in lowered or "magang" in lowered:
        return 0.35
    if "freelance" in lowered or "self-employed" in lowered:
        return 0.55
    if "part-time" in lowered or "part time" in lowered:
        return 0.60
    if "contract" in lowered or "kontrak" in lowered:
        return 0.85
    return 1.0


def _parse_date_range(text: str) -> tuple[date | None, date | None]:
    normalized = text.lower().replace("–", "-").replace("—", "-").replace("â€“", "-").replace("â€”", "-")
    patterns = [
        r"([a-z]{3,9}\s+\d{4})\s*[-]\s*((?:present|current|now|saat ini)|[a-z]{3,9}\s+\d{4})",
        r"(\d{1,2}/\d{4})\s*[-]\s*((?:present|current|now|saat ini)|\d{1,2}/\d{4})",
        r"(\d{4})\s*[-]\s*((?:present|current|now|saat ini)|\d{4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalized, re.I)
        if not match:
            continue
        start = _parse_date_token(match.group(1), is_end=False)
        end = _parse_date_token(match.group(2), is_end=True)
        if start and end:
            return start, end
    return None, None


def _parse_date_token(token: str, is_end: bool) -> date | None:
    token = token.strip().lower()
    if token in {"present", "current", "now", "saat ini"}:
        today = date.today()
        return date(today.year, today.month, 1)

    month_lookup = {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }
    month_year = re.match(r"([a-z]{3,9})\s+(\d{4})", token)
    if month_year:
        month = month_lookup.get(month_year.group(1))
        if month:
            return date(int(month_year.group(2)), month, 1)

    numeric = re.match(r"(\d{1,2})/(\d{4})", token)
    if numeric:
        return date(int(numeric.group(2)), int(numeric.group(1)), 1)

    year = re.match(r"(\d{4})", token)
    if year:
        return date(int(year.group(1)), 12 if is_end else 1, 1)
    return None


def _candidate_status(skill_diagnostics: dict[str, Any], rejection_reasons: list[Any]) -> tuple[str, float | None, list[str]]:
    missing_required = skill_diagnostics["missing_required_skills"]
    missing_technical = skill_diagnostics["missing_required_technical_skills"]
    missing_core = [skill for skill in missing_technical if skill in CORE_TECHNICAL_REQUIREMENTS]
    technical_required_coverage = skill_diagnostics["technical_required_coverage"]
    normalized_reasons = [str(reason).lower() for reason in rejection_reasons]
    hard_unknown = any("available" in reason or "asap" in reason or "not confirm" in reason or "unconfirmed" in reason for reason in normalized_reasons)
    experience_fail = any("below hard requirement" in reason for reason in normalized_reasons)

    if experience_fail or technical_required_coverage < 0.20:
        reasons = _specific_failure_reasons(skill_diagnostics, rejection_reasons)
        return "fail", 49.0, reasons or ["Candidate fails one or more hard requirements."]
    if missing_core or hard_unknown:
        reasons = _specific_failure_reasons(skill_diagnostics, rejection_reasons)
        return "review", None, reasons or ["Candidate requires manual review for missing core requirement evidence."]
    if missing_required:
        skill_diagnostics["advisory_missing_requirements"] = missing_required
    return "pass", None, []


def _specific_failure_reasons(skill_diagnostics: dict[str, Any], rejection_reasons: list[Any]) -> list[str]:
    reasons: list[str] = []
    missing_technical = skill_diagnostics["missing_required_technical_skills"]
    missing_nontechnical = skill_diagnostics["missing_required_non_technical_skills"]
    technical_coverage = skill_diagnostics["technical_required_coverage"] * 100

    if missing_technical:
        reasons.append(f"Missing required technical skill evidence: {', '.join(missing_technical)}.")
    if missing_nontechnical:
        reasons.append(f"Missing required non-technical skill evidence: {', '.join(missing_nontechnical)}.")
    if technical_coverage < 50:
        reasons.append(f"Technical requirement coverage is too low: {technical_coverage:.0f}%.")
    for reason in rejection_reasons:
        text = str(reason)
        if text and text not in reasons:
            reasons.append(text)
    return reasons


def _explanation_profile(
    profile: dict[str, Any],
    scores: dict[str, Any],
    skill_diagnostics: dict[str, Any],
    experience_diagnostics: dict[str, float],
) -> dict[str, Any]:
    return {
        "candidate_name": profile.get("full_name") or "Unknown",
        "current_role": profile.get("current_role"),
        "top_skills": profile.get("skills") or [],
        "education": profile.get("education") or [],
        "deterministic_scores": scores,
        "skill_evidence": {
            "technical_skill_score": skill_diagnostics["technical_skill_score"],
            "non_technical_skill_score": skill_diagnostics["non_technical_skill_score"],
            "missing_required_technical_skills": skill_diagnostics["missing_required_technical_skills"],
            "missing_required_non_technical_skills": skill_diagnostics["missing_required_non_technical_skills"],
        },
        "experience_evidence": {
            "adjusted_years": experience_diagnostics["candidate_years"],
            "reported_years": experience_diagnostics["reported_years"],
            "minimum_years": experience_diagnostics["minimum_years"],
            "role_relevance": experience_diagnostics["role_score"],
            "domain_relevance": experience_diagnostics["domain_score"],
        },
    }


def _explanation_requirements(requirements: dict[str, Any]) -> dict[str, Any]:
    return {
        "role_title": requirements.get("role_title"),
        "required_skills": requirements.get("required_skills") or [],
        "preferred_skills": requirements.get("preferred_skills") or [],
        "minimum_years_experience": requirements.get("minimum_years_experience"),
        "required_education": requirements.get("required_education") or [],
        "hard_requirements": requirements.get("hard_requirements") or [],
        "responsibilities": requirements.get("responsibilities") or [],
        "instruction": "Explain the deterministic ranking from these scores and evidence only. Do not change the score.",
    }


def _clean_explanation(explanation: str) -> str:
    cleaned = explanation.strip()
    cleaned = cleaned.replace("hence a score of 75/100", "therefore the candidate remains a good but incomplete fit")
    cleaned = cleaned.replace("score of 75/100", "good but incomplete fit")
    return cleaned


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _template_explanation(scores: dict[str, Any], status: str) -> str:
    return (
        f"Candidate status: {status}. Skill match {scores['semantic_skill_match']:.1f}, "
        f"experience relevance {scores['experience_relevance']:.1f}, "
        f"education fit {scores['education_fit']:.1f}."
    )
