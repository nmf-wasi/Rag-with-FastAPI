import pytest
from app.src import main

ASK_PATH = "/ask"


@pytest.mark.ask
def test_empty_question_is_422(client):
    response = client.post(ASK_PATH, json={"question": ""})
    assert response.status_code == 422


@pytest.mark.ask
def test_answered(client, monkeypatch):
    def fake_ask(question):
        return {
            "found": True,
            "answer": "Classification",
            "top_distance": 1.02,
        }

    monkeypatch.setattr(main, "ask", fake_ask)
    response = client.post(ASK_PATH, json={"question": "anything"})
    assert response.status_code == 200
    assert response.json()["found"] == True


@pytest.mark.ask
def test_skipped(client, monkeypatch):
    def fake_ask(queston):
        return {
            "found": False,
            "answer": None,
            "top_distance": 1.87,
        }

    monkeypatch.setattr(main, "ask", fake_ask)
    response = client.post(ASK_PATH, json={"question": "anything"})
    assert response.status_code == 200
    assert response.json()["found"] == False
