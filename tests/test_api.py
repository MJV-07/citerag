"""HTTP-layer tests. Skipped automatically when fastapi / httpx are not installed."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from citerag.api import create_app  # noqa: E402
from citerag.errors import LLMError  # noqa: E402
from citerag.llm import FakeLLM  # noqa: E402
from citerag.pipeline import RagPipeline  # noqa: E402


@pytest.fixture()
def client(index):
    return TestClient(create_app(RagPipeline(index, FakeLLM())))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0 and body["llm"] == "fake"


def test_ask_returns_cited_answer(client):
    r = client.post("/ask", json={"question": "Which encryption is used for data at rest?"})
    assert r.status_code == 200
    body = r.json()
    assert "AES-256" in body["answer"]
    assert body["citations"][0]["doc_id"] == "security"
    assert body["verification"]["all_supported"] is True


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_llm_failure_maps_to_502(index):
    class Broken:
        name = "broken"

        def complete(self, *a, **k):
            raise LLMError("upstream down")

    app = create_app(RagPipeline(index, Broken()))
    r = TestClient(app).post("/ask", json={"question": "How many requests per minute does the Pro plan allow?"})
    assert r.status_code == 502
    assert "upstream" not in r.text  # provider details are not leaked to clients
