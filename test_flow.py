import pytest
from unittest.mock import MagicMock
from agent import PersonaPlexAgent
from rag_service import RAGService
from models import PersonaPlexUserTextEvent, RAGResponse, Status, Role

def test_full_flow_mocked():
    # Mock RAGService
    mock_rag_service = MagicMock(spec=RAGService)

    # Configure mock for first call
    mock_rag_service.process_request.side_effect = [
        RAGResponse(
            session_id="test_session",
            status=Status.SUCCESS,
            answer="AI stands for Artificial Intelligence.",
            sources=["source1"]
        ),
        RAGResponse(
            session_id="test_session",
            status=Status.SUCCESS,
            answer="AI can be categorized into narrow and general AI.",
            sources=["source2"]
        )
    ]

    agent = PersonaPlexAgent(mock_rag_service)
    session_id = "test_session"

    # First turn
    user_event = PersonaPlexUserTextEvent(
        session_id=session_id,
        user_text="What is AI?"
    )
    agent_event = agent.handle_user_event(user_event)

    assert "Artificial Intelligence" in agent_event.agent_text
    assert len(agent.histories[session_id]) == 2
    assert agent.histories[session_id][0].content == "What is AI?"
    assert agent.histories[session_id][0].role == Role.USER

    # Second turn
    user_event2 = PersonaPlexUserTextEvent(
        session_id=session_id,
        user_text="Tell me more."
    )
    agent_event2 = agent.handle_user_event(user_event2)
    assert "categorized" in agent_event2.agent_text
    assert len(agent.histories[session_id]) == 4
    assert agent.histories[session_id][2].content == "Tell me more."

def test_error_handling_mocked():
    mock_rag_service = MagicMock(spec=RAGService)
    mock_rag_service.process_request.return_value = RAGResponse(
        session_id="error_session",
        status=Status.ERROR,
        error_message="Mocked error"
    )

    agent = PersonaPlexAgent(mock_rag_service)

    user_event = PersonaPlexUserTextEvent(
        session_id="error_session",
        user_text="trigger error"
    )
    agent_event = agent.handle_user_event(user_event)

    assert "Mocked error" in agent_event.agent_text
    # History should NOT be updated on error
    assert len(agent.histories.get("error_session", [])) == 0
