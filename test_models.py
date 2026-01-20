import pytest
from models import PersonaPlexUserTextEvent, RAGRequest, RAGResponse, PersonaPlexAgentTextEvent, Status, Role
from datetime import datetime

def test_user_event_creation():
    event = PersonaPlexUserTextEvent(
        session_id="s1",
        user_text="hello"
    )
    assert event.session_id == "s1"
    assert event.user_text == "hello"
    assert event.message_id is None

def test_rag_request_validation():
    request = RAGRequest(
        session_id="s1",
        question="how are you?"
    )
    assert request.session_id == "s1"
    assert request.question == "how are you?"
    assert request.history is None

def test_rag_response_enum():
    response = RAGResponse(
        session_id="s1",
        status=Status.SUCCESS,
        answer="good"
    )
    assert response.status == Status.SUCCESS
    assert response.status == "success"

def test_agent_event_defaults():
    event = PersonaPlexAgentTextEvent(
        session_id="s1",
        agent_text="hi"
    )
    assert event.interruptible is True
