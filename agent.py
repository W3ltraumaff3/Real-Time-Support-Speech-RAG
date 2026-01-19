from models import (
    PersonaPlexUserTextEvent,
    RAGRequest,
    RAGResponse,
    PersonaPlexAgentTextEvent,
    Status,
    HistoryItem,
    Role
)
from rag_service import RAGService
from typing import Dict, List

class PersonaPlexAgent:
    def __init__(self, rag_service: RAGService):
        self.rag_service = rag_service
        self.histories: Dict[str, List[HistoryItem]] = {}

    def handle_user_event(self, event: PersonaPlexUserTextEvent) -> PersonaPlexAgentTextEvent:
        """
        Verarbeitet ein eingehendes User-Event, fragt den RAG-Service ab und gibt ein Agent-Event zurück.
        """
        session_id = event.session_id
        if session_id not in self.histories:
            self.histories[session_id] = []

        # Vorbereitung der RAG-Anfrage
        rag_request = RAGRequest(
            session_id=session_id,
            request_id=event.message_id,
            question=event.user_text,
            history=self.histories[session_id]
        )

        # Abfrage des RAG-Services
        rag_response = self.rag_service.process_request(rag_request)

        # Verarbeitung der Antwort
        if rag_response.status == Status.SUCCESS:
            agent_text = rag_response.answer
            # Historie aktualisieren
            self.histories[session_id].append(HistoryItem(role=Role.USER, content=event.user_text))
            self.histories[session_id].append(HistoryItem(role=Role.ASSISTANT, content=agent_text))
        else:
            agent_text = f"Entschuldigung, es gab einen Fehler: {rag_response.error_message}"

        # Erstellung des Agent-Events
        return PersonaPlexAgentTextEvent(
            session_id=session_id,
            agent_text=agent_text
        )
