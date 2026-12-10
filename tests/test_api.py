import pytest
from fastapi.testclient import TestClient

import main
from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_lifespan_retriever(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert hasattr(app.state, "retriever")
    assert app.state.retriever.embeddings.shape[0] > 0


def test_ask_success_with_citations(client, monkeypatch):
    def fake_generate_answer(question, chunks):
        assert len(chunks) == 5
        return {
            "answered": True,
            "answer": "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation.",
            "citations": [
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": "Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.",
                }
            ],
        }

    monkeypatch.setattr(main, "generate_answer", fake_generate_answer)

    question = "How many days of annual leave do I get after probation?"
    resp = client.post("/ask", json={"question": question})
    assert resp.status_code == 200
    body = resp.json()
    assert body["question"] == question
    assert body["answered"] is True
    assert len(body["citations"]) == 1
    assert body["citations"][0]["doc_id"] == "01_annual_leave_policy"


def test_ask_refusal_response(client, monkeypatch):
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question, chunks: {
            "answered": False,
            "answer": "The policy documents do not contain information about this.",
            "citations": [],
        },
    )

    question = "What is the vesting schedule for stock options?"
    resp = client.post("/ask", json={"question": question})
    assert resp.status_code == 200
    assert resp.json() == {
        "question": question,
        "answered": False,
        "answer": "The policy documents do not contain information about this.",
        "citations": [],
    }


def test_ask_custom_top_k_passes_exact_chunk_count(client, monkeypatch):
    captured = {}

    def fake_generate_answer(question, chunks):
        captured["count"] = len(chunks)
        return {
            "answered": True,
            "answer": "Mocked answer.",
            "citations": [],
        }

    monkeypatch.setattr(main, "generate_answer", fake_generate_answer)

    question = "How many days of annual leave?"
    resp = client.post("/ask", json={"question": question, "top_k": 2})
    assert resp.status_code == 200
    assert resp.json()["question"] == question
    assert captured["count"] == 2


def test_ask_whitespace_question_returns_400(client):
    resp = client.post("/ask", json={"question": "   \n\t  "})
    assert resp.status_code == 400
    body = resp.json()
    assert "error" in body
    assert "empty" in body["error"].lower()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "a" * 1001},
        {"question": 123},
        {"question": "Annual leave?", "top_k": 0},
        {"question": "Annual leave?", "top_k": -1},
        {"question": "Annual leave?", "top_k": 16},
        {"question": "Annual leave?", "top_k": "three"},
    ],
)
def test_ask_invalid_payloads_return_422(client, payload):
    resp = client.post("/ask", json=payload)
    assert resp.status_code == 422
    assert "error" in resp.json()


def test_ask_generator_runtime_error_returns_500(client, monkeypatch):
    def boom(question, chunks):
        raise RuntimeError("Upstream OpenRouter failure")

    monkeypatch.setattr(main, "generate_answer", boom)

    resp = client.post("/ask", json={"question": "What is the sick leave policy?"})
    assert resp.status_code == 500
    assert "Upstream OpenRouter failure" in resp.json()["error"]