from agent import PersonaPlexAgent
from rag_service import RAGService
from models import PersonaPlexUserTextEvent, Status

def test_full_flow():
    rag_service = RAGService()
    agent = PersonaPlexAgent(rag_service)
    session_id = "test_session"

    # First turn
    user_event = PersonaPlexUserTextEvent(
        session_id=session_id,
        user_text="What is AI?"
    )
    agent_event = agent.handle_user_event(user_event)

    assert "What is AI?" in agent_event.agent_text
    assert len(agent.histories[session_id]) == 2
    assert agent.histories[session_id][0].content == "What is AI?"

    # Second turn
    user_event2 = PersonaPlexUserTextEvent(
        session_id=session_id,
        user_text="Tell me more."
    )
    agent_event2 = agent.handle_user_event(user_event2)
    assert "Tell me more." in agent_event2.agent_text
    assert len(agent.histories[session_id]) == 4

def test_error_handling():
    rag_service = RAGService()
    agent = PersonaPlexAgent(rag_service)

    user_event = PersonaPlexUserTextEvent(
        session_id="error_session",
        user_text="trigger error"
    )
    agent_event = agent.handle_user_event(user_event)

    assert "Simulated error" in agent_event.agent_text
    # History should NOT be updated on error in my current implementation (optional choice)
    assert "error_session" not in agent.histories or len(agent.histories["error_session"]) == 0
