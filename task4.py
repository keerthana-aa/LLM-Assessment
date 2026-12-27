import os
import secrets
import uuid
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

load_dotenv()
MAX_CHARS = 2000


class Settings(BaseModel):
    app_api_key: str
    groq_api_key: str
    model: str = "openai/gpt-oss-20b"


class ChatRequest(BaseModel):
    # Empty gives 422 here. Over 2000 characters gives 413 in the route.
    message: str = Field(min_length=1)


class SessionOut(BaseModel):
    session_id: str


class Message(BaseModel):
    role: str
    content: str


@lru_cache
def get_settings():
    return Settings(
        app_api_key=os.getenv("APP_API_KEY", ""),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
    )


def get_llm(settings: Settings = Depends(get_settings)):
    return AsyncOpenAI(
        api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1"
    )


STORE: dict[str, list] = {}  # in-memory: cleared when the server restarts


def get_store():
    return STORE


async def require_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
):
    if x_api_key is None:
        raise HTTPException(401, "API key missing")
    expected = settings.app_api_key.encode()
    if not expected or not secrets.compare_digest(x_api_key.encode(), expected):
        raise HTTPException(403, "Invalid API key")


def find_session(session_id: str, store: dict):
    if session_id not in store:
        raise HTTPException(404, "Session not found")
    return store[session_id]


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["x-api-key", "Content-Type"],
)


def error_body(status, message):
    return JSONResponse(
        status_code=status, content={"error": {"code": status, "message": message}}
    )


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, error: StarletteHTTPException):
    return error_body(error.status_code, error.detail)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    return error_body(422, "Invalid request body")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/sessions", response_model=SessionOut, dependencies=[Depends(require_key)])
async def create_session(store: dict = Depends(get_store)):
    session_id = str(uuid.uuid4())
    store[session_id] = []
    return SessionOut(session_id=session_id)


@app.post(
    "/sessions/{session_id}/chat",
    response_model=Message,
    dependencies=[Depends(require_key)],
)
async def chat(
    session_id: str,
    body: ChatRequest,
    settings: Settings = Depends(get_settings),
    llm=Depends(get_llm),
    store: dict = Depends(get_store),
):
    history = find_session(session_id, store)
    if len(body.message) > MAX_CHARS:
        raise HTTPException(413, "Message is too long")
    user = {"role": "user", "content": body.message}
    try:
        response = await llm.chat.completions.create(
            model=settings.model, messages=history[-10:] + [user]
        )
        answer = response.choices[0].message.content or ""
    except Exception as error:
        print("LLM error:", error)
        raise HTTPException(502, "LLM service failed")
    reply = {"role": "assistant", "content": answer}
    history.extend([user, reply])  # saved only when the call succeeds
    return reply


@app.get(
    "/sessions/{session_id}/messages",
    response_model=list[Message],
    dependencies=[Depends(require_key)],
)
async def get_messages(session_id: str, store: dict = Depends(get_store)):
    return find_session(session_id, store)