# Automated CV Screening System

PoC app for the AI Specialist technical assessment. It parses job descriptions and CVs, extracts structured data with an LLM, scores candidates against job criteria, ranks them, and shows explainable results in a React dashboard.

## Local Services

PostgreSQL runs with Docker Compose:

```powershell
docker compose up -d postgres
```

The project uses port `5433` on the host because `5432` was already in use.

## Environment

Copy `.env.example` to `.env` if needed, then fill:

```env
OPENAI_API_KEY=
DEEPSEEK_API_KEY=
PRIMARY_LLM_PROVIDER=openai
```

Use `PRIMARY_LLM_PROVIDER=deepseek` to route JSON extraction and reasoning to DeepSeek instead.

Current defaults:

```env
OPENAI_MODEL=gpt-5-mini
DEEPSEEK_MODEL=deepseek-v4-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## Backend

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r backend\requirements.txt
.\.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --reload
```

API docs:

```text
http://localhost:8000/docs
```

## Frontend

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Dashboard:

```text
http://localhost:5173
```

## Workflow

1. Create a job from a job description.
2. Upload PDF, DOCX, or TXT CV files.
3. Review ranked candidates and explanations.
4. Open a candidate detail view for score evidence, strengths, and weaknesses.
5. Generate interview questions or a dummy interview invitation.
6. Export the shortlist as CSV.
