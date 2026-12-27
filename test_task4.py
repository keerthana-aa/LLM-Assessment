from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from task4 import Settings, app, get_llm, get_settings, get_store

HEADERS = {"x-api-key": "test-key"}


@pytest.fixture
def llm():
    answer = NS(choices=[NS(message=NS(content="Mock answer"))])
    create = AsyncMock(return_value=answer)
    return NS(chat=NS(completions=NS(create=create)))


@pytest.fixture
def client(llm):
    store = {}
    settings = Settings(app_api_key="test-key", groq_api_key="fake")
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def new_session(client):
    return client.post("/sessions", headers=HEADERS).json()["session_id"]


def chat(client, session_id, message):
    url = f"/sessions/{session_id}/chat"
    return client.post(url, headers=HEADERS, json={"message": message})


def test_health_is_public(client):
    assert client.get("/health").status_code == 200


def test_missing_key(client):
    status = client.post("/sessions").status_code
    print("No key ->", status)
    assert status == 401


def test_wrong_key(client):
    status = client.post("/sessions", headers={"x-api-key": "bad"}).status_code
    print("Wrong key ->", status)
    assert status == 403


def test_chat_and_history(client):
    session_id = new_session(client)
    assert chat(client, session_id, "Hi").json()["content"] == "Mock answer"
    url = f"/sessions/{session_id}/messages"
    saved = client.get(url, headers=HEADERS).json()
    assert [m["role"] for m in saved] == ["user", "assistant"]


def test_empty_message(client):
    response = chat(client, new_session(client), "")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == 422


def test_message_too_long(client):
    assert chat(client, new_session(client), "a" * 2001).status_code == 413


def test_unknown_session(client):
    response = chat(client, "nope", "Hi")
    assert response.status_code == 404
    assert response.json() == {"error": {"code": 404, "message": "Session not found"}}


def test_llm_failure(client, llm):
    llm.chat.completions.create.side_effect = RuntimeError("down")
    assert chat(client, new_session(client), "Hi").status_code == 502


def test_cors(client):
    good = client.get("/health", headers={"Origin": "http://localhost:5500"})
    bad = client.get("/health", headers={"Origin": "http://evil.test"})
    assert good.headers["access-control-allow-origin"] == "http://localhost:5500"
    assert "access-control-allow-origin" not in bad.headers