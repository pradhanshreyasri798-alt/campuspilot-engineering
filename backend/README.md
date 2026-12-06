# CampusPilot AI backend

Python 3.11+ FastAPI API with SQLite, username/password JWT authentication, PDF/CSV parsing, and optional Gemini generation. Swagger UI is available at `/docs`.

## Run locally

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

# Optional. Without a Gemini key, AI routes return offline demo results.
export GEMINI_API_KEY="your-Google-AI-Studio-key"
export JWT_SECRET="replace-with-a-long-random-secret"
uvicorn main:app --reload
```

The SQLite database is created as `backend/campuspilot_eng.db`. Set `DATABASE_PATH` to change it. Configure `CORS_ORIGINS` as a comma-separated list when the frontend is hosted elsewhere. Set `ENVIRONMENT=production` to require an explicitly configured JWT secret.

## API overview

- `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/demo`
- Authenticated course, task, and schedule CRUD endpoints under `/api`
- Authenticated `POST /api/upload/pdf` and `/api/upload/csv` (10 MB max)
- Authenticated Gemini-assisted `POST /api/ai/digest`, `/api/ai/exam-plan`, `/api/ai/lab-report`

Tokens use the standard `Authorization: Bearer <token>` header. Request models reject unexpected fields. Do not treat generated AI content as a substitute for verified course or laboratory information.
