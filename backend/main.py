from __future__ import annotations

import csv
import io
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

import jwt
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pypdf import PdfReader

from ai_service import generate_digest, generate_exam_plan, generate_lab_report

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "campuspilot_eng.db")))
JWT_SECRET = os.getenv("JWT_SECRET", "local-development-only-change-me")
JWT_ALGORITHM = "HS256"
TOKEN_HOURS = int(os.getenv("TOKEN_HOURS", "24"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

if os.getenv("ENVIRONMENT", "development").lower() == "production" and JWT_SECRET == "local-development-only-change-me":
    raise RuntimeError("Set a strong JWT_SECRET before running in production")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer = HTTPBearer(auto_error=False)


def connect_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    return conn


def initialize_database() -> None:
    with connect_db() as db:
        db.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                professor TEXT,
                credits INTEGER NOT NULL DEFAULT 3 CHECK(credits BETWEEN 1 AND 12),
                created_at TEXT NOT NULL,
                UNIQUE(user_id, code)
            );
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                description TEXT,
                task_type TEXT NOT NULL DEFAULT 'assignment',
                due_at TEXT,
                priority TEXT NOT NULL DEFAULT 'medium' CHECK(priority IN ('low','medium','high')),
                completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0,1)),
                course_id INTEGER REFERENCES courses(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS schedule_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                location TEXT,
                start_at TEXT NOT NULL,
                end_at TEXT NOT NULL,
                course_code TEXT,
                item_type TEXT NOT NULL DEFAULT 'class',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_courses_user ON courses(user_id);
            CREATE INDEX IF NOT EXISTS idx_tasks_user_due ON tasks(user_id, due_at);
            CREATE INDEX IF NOT EXISTS idx_schedule_user_start ON schedule_items(user_id, start_at);
            """
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="CampusPilot AI — Engineering Edition API",
    description="Academic productivity API with JWT authentication and optional Gemini-powered helpers.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [origin.strip() for origin in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuthInput(StrictModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class UserOut(StrictModel):
    id: int
    username: str
    created_at: str


class AuthOut(StrictModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class CourseInput(StrictModel):
    code: str = Field(min_length=2, max_length=30)
    name: str = Field(min_length=2, max_length=150)
    professor: str | None = Field(default=None, max_length=100)
    credits: int = Field(default=3, ge=1, le=12)


class CourseOut(CourseInput):
    id: int
    user_id: int
    created_at: str


class TaskInput(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=3000)
    task_type: str = Field(default="assignment", min_length=1, max_length=40)
    due_at: str | None = Field(default=None, max_length=64)
    priority: str = "medium"
    completed: bool = False
    course_id: int | None = None

    @field_validator("priority")
    @classmethod
    def valid_priority(cls, value: str) -> str:
        if value not in {"low", "medium", "high"}:
            raise ValueError("priority must be low, medium, or high")
        return value


class TaskOut(TaskInput):
    id: int
    user_id: int
    created_at: str


class ScheduleInput(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    location: str | None = Field(default=None, max_length=200)
    start_at: str = Field(min_length=1, max_length=64)
    end_at: str = Field(min_length=1, max_length=64)
    course_code: str | None = Field(default=None, max_length=30)
    item_type: str = Field(default="class", max_length=40)


class ScheduleOut(ScheduleInput):
    id: int
    user_id: int
    created_at: str


class DigestInput(StrictModel):
    context: str = Field(min_length=1, max_length=20000)


class ExamPlanInput(StrictModel):
    subject: str = Field(min_length=1, max_length=100)
    syllabus_text: str = Field(min_length=1, max_length=20000)
    days_available: int = Field(default=7, ge=1, le=90)


class LabReportInput(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    objective: str = Field(min_length=1, max_length=2000)
    observations: str = Field(min_length=1, max_length=10000)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db():
    db = connect_db()
    try:
        yield db
    finally:
        db.close()


Db = Annotated[sqlite3.Connection, Depends(get_db)]


def issue_token(user_id: int, username: str) -> str:
    issued = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": str(user_id), "username": username, "iat": issued,
         "exp": issued + timedelta(hours=TOKEN_HOURS)},
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    db: Db,
) -> sqlite3.Row:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Bearer token required", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})
    user = db.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="User no longer exists")
    return user


User = Annotated[sqlite3.Row, Depends(current_user)]


def auth_response(user: sqlite3.Row) -> AuthOut:
    return AuthOut(
        access_token=issue_token(user["id"], user["username"]),
        user=UserOut(id=user["id"], username=user["username"], created_at=user["created_at"]),
    )


def owned_course(db: sqlite3.Connection, course_id: int | None, user_id: int) -> None:
    if course_id is not None and not db.execute(
        "SELECT 1 FROM courses WHERE id = ? AND user_id = ?", (course_id, user_id)
    ).fetchone():
        raise HTTPException(status_code=404, detail="Course not found")


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "CampusPilot Engineering API"}


@app.post("/api/auth/register", response_model=AuthOut, status_code=201)
def register(payload: AuthInput, db: Db) -> AuthOut:
    try:
        cursor = db.execute(
            "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
            (payload.username, pwd_context.hash(payload.password), now_iso()),
        )
        db.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username is already taken")
    return auth_response(db.execute("SELECT id, username, created_at FROM users WHERE id = ?", (cursor.lastrowid,)).fetchone())


@app.post("/api/auth/login", response_model=AuthOut)
def login(payload: AuthInput, db: Db) -> AuthOut:
    user = db.execute("SELECT * FROM users WHERE username = ? COLLATE NOCASE", (payload.username,)).fetchone()
    if user is None or not pwd_context.verify(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return auth_response(user)


@app.post("/api/demo", response_model=AuthOut)
def judge_demo(db: Db) -> AuthOut:
    username = f"demo_{uuid.uuid4().hex[:12]}"
    timestamp = now_iso()
    cursor = db.execute(
        "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, pwd_context.hash(uuid.uuid4().hex), timestamp),
    )
    user_id = cursor.lastrowid
    course1 = db.execute(
        "INSERT INTO courses(user_id, code, name, professor, credits, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, "CE301", "Structural Analysis", "Dr. Iyer", 4, timestamp),
    ).lastrowid
    db.execute(
        "INSERT INTO courses(user_id, code, name, professor, credits, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, "CS245", "Algorithms & Data Structures", "Prof. Rao", 4, timestamp),
    )
    db.execute(
        "INSERT INTO tasks(user_id, title, description, task_type, due_at, priority, course_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (user_id, "Structural Beam Analysis", "Complete the indeterminate beam analysis", "assignment",
         (datetime.now(timezone.utc) + timedelta(days=2)).isoformat(), "high", course1, timestamp),
    )
    db.execute(
        "INSERT INTO tasks(user_id, title, description, task_type, due_at, priority, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (user_id, "Algorithms Lab 07", "Implement Dijkstra shortest path", "lab",
         (datetime.now(timezone.utc) + timedelta(days=4)).isoformat(), "medium", timestamp),
    )
    db.commit()
    return auth_response(db.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)).fetchone())


@app.get("/api/courses", response_model=list[CourseOut])
def list_courses(user: User, db: Db) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute("SELECT * FROM courses WHERE user_id = ? ORDER BY code", (user["id"],))]


@app.post("/api/courses", response_model=CourseOut, status_code=201)
def create_course(payload: CourseInput, user: User, db: Db) -> dict[str, Any]:
    try:
        cursor = db.execute(
            "INSERT INTO courses(user_id, code, name, professor, credits, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user["id"], payload.code.strip(), payload.name.strip(), payload.professor, payload.credits, now_iso()),
        )
        db.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="A course with that code already exists")
    return dict(db.execute("SELECT * FROM courses WHERE id = ?", (cursor.lastrowid,)).fetchone())


@app.delete("/api/courses/{course_id}", status_code=204)
def delete_course(course_id: int, user: User, db: Db) -> None:
    cursor = db.execute("DELETE FROM courses WHERE id = ? AND user_id = ?", (course_id, user["id"]))
    db.commit()
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Course not found")


@app.get("/api/tasks", response_model=list[TaskOut])
def list_tasks(user: User, db: Db) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT * FROM tasks WHERE user_id = ? ORDER BY (due_at IS NULL), due_at, id", (user["id"],)
    )
    return [{**dict(row), "completed": bool(row["completed"])} for row in rows]


@app.post("/api/tasks", response_model=TaskOut, status_code=201)
def create_task(payload: TaskInput, user: User, db: Db) -> dict[str, Any]:
    owned_course(db, payload.course_id, user["id"])
    values = payload.model_dump()
    cursor = db.execute(
        "INSERT INTO tasks(user_id, title, description, task_type, due_at, priority, completed, course_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (user["id"], values["title"], values["description"], values["task_type"], values["due_at"],
         values["priority"], int(values["completed"]), values["course_id"], now_iso()),
    )
    db.commit()
    row = dict(db.execute("SELECT * FROM tasks WHERE id = ?", (cursor.lastrowid,)).fetchone())
    row["completed"] = bool(row["completed"])
    return row


@app.patch("/api/tasks/{task_id}", response_model=TaskOut)
def update_task(task_id: int, payload: TaskInput, user: User, db: Db) -> dict[str, Any]:
    owned_course(db, payload.course_id, user["id"])
    values = payload.model_dump()
    cursor = db.execute(
        "UPDATE tasks SET title=?, description=?, task_type=?, due_at=?, priority=?, completed=?, course_id=? WHERE id=? AND user_id=?",
        (values["title"], values["description"], values["task_type"], values["due_at"], values["priority"],
         int(values["completed"]), values["course_id"], task_id, user["id"]),
    )
    db.commit()
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Task not found")
    row = dict(db.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone())
    row["completed"] = bool(row["completed"])
    return row


@app.delete("/api/tasks/{task_id}", status_code=204)
def delete_task(task_id: int, user: User, db: Db) -> None:
    cursor = db.execute("DELETE FROM tasks WHERE id = ? AND user_id = ?", (task_id, user["id"]))
    db.commit()
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Task not found")


@app.get("/api/schedule", response_model=list[ScheduleOut])
def list_schedule(user: User, db: Db) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute("SELECT * FROM schedule_items WHERE user_id = ? ORDER BY start_at", (user["id"],))]


@app.post("/api/schedule", response_model=ScheduleOut, status_code=201)
def create_schedule(payload: ScheduleInput, user: User, db: Db) -> dict[str, Any]:
    try:
        start = datetime.fromisoformat(payload.start_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(payload.end_at.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(status_code=422, detail="start_at and end_at must be ISO-8601 datetimes")
    if end <= start:
        raise HTTPException(status_code=422, detail="end_at must be after start_at")
    cursor = db.execute(
        "INSERT INTO schedule_items(user_id, title, location, start_at, end_at, course_code, item_type, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (user["id"], payload.title, payload.location, payload.start_at, payload.end_at, payload.course_code, payload.item_type, now_iso()),
    )
    db.commit()
    return dict(db.execute("SELECT * FROM schedule_items WHERE id = ?", (cursor.lastrowid,)).fetchone())


async def read_upload(file: UploadFile, suffix: str) -> bytes:
    if not file.filename or not file.filename.lower().endswith(suffix):
        raise HTTPException(status_code=400, detail=f"Only {suffix.upper()} files are supported")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit")
    return data


@app.post("/api/upload/pdf")
async def upload_pdf(
    file: Annotated[UploadFile, File()],
    user: User,
) -> dict[str, Any]:
    data = await read_upload(file, ".pdf")
    try:
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not parse this PDF") from exc
    return {"filename": file.filename, "pages": len(reader.pages), "text": text[:20000]}


@app.post("/api/upload/csv")
async def upload_csv(
    file: Annotated[UploadFile, File()],
    user: User,
) -> dict[str, Any]:
    data = await read_upload(file, ".csv")
    try:
        text = data.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(status_code=400, detail="Could not parse this CSV as UTF-8")
    return {"filename": file.filename, "headers": reader.fieldnames or [], "rows": rows[:500]}


@app.post("/api/ai/digest")
async def ai_digest(payload: DigestInput, _: User) -> dict[str, Any]:
    return await generate_digest(payload.context)


@app.post("/api/ai/exam-plan")
async def ai_exam_plan(payload: ExamPlanInput, _: User) -> dict[str, Any]:
    return await generate_exam_plan(payload.subject, payload.syllabus_text, payload.days_available)


@app.post("/api/ai/lab-report")
async def ai_lab_report(payload: LabReportInput, _: User) -> dict[str, Any]:
    return await generate_lab_report(payload.title, payload.objective, payload.observations)
