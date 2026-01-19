from models import PersonaPlexUserTextEvent
from rag_service import RAGService
from agent import PersonaPlexAgent
import uuid
from datetime import datetime

def main():
    # 1. Initialisierung
    rag_service = RAGService()
    agent = PersonaPlexAgent(rag_service)

    session_id = str(uuid.uuid4())

    # 2. Erste User-Anfrage
    print("--- User schickt erste Nachricht ---")
    user_event1 = PersonaPlexUserTextEvent(
        session_id=session_id,
        message_id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        user_text="Was ist PersonaPlex?"
    )
    print(f"User: {user_event1.user_text}")

    agent_event1 = agent.handle_user_event(user_event1)
    print(f"Agent: {agent_event1.agent_text}")
    print()

    # 3. Zweite User-Anfrage (Kontext-Check)
    print("--- User schickt zweite Nachricht (Kontext) ---")
    user_event2 = PersonaPlexUserTextEvent(
        session_id=session_id,
        message_id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        user_text="Kannst du mir mehr darüber erzählen?"
    )
    print(f"User: {user_event2.user_text}")

    agent_event2 = agent.handle_user_event(user_event2)
    print(f"Agent: {agent_event2.agent_text}")
    print()

    # 4. Fehlerfall simulieren
    print("--- User provoziert Fehler ---")
    user_event3 = PersonaPlexUserTextEvent(
        session_id=session_id,
        message_id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        user_text="Simuliere einen Error bitte."
    )
    print(f"User: {user_event3.user_text}")

    agent_event3 = agent.handle_user_event(user_event3)
    print(f"Agent: {agent_event3.agent_text}")

if __name__ == "__main__":
    main()
