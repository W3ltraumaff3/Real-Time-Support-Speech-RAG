from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class PersonaPlexUserTextEvent(BaseModel):
    """Eingehendes Transkript vom User."""
    session_id: str
    message_id: Optional[str] = Field(None, description="UUID zur Nachverfolgung")
    timestamp: Optional[datetime] = None
    user_text: str


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class HistoryItem(BaseModel):
    role: Role
    content: str


class RAGRequest(BaseModel):
    """Anfrage an den RAG-Service."""
    session_id: str
    request_id: Optional[str] = Field(None, description="Referenz auf message_id des Events")
    question: str
    system_instruction: Optional[str] = Field(
        None, description="Optional: Anweisung für den Stil (z.B. 'Antworte kurz'), damit es zur Persona passt."
    )
    history: Optional[List[HistoryItem]] = None


class Status(str, Enum):
    SUCCESS = "success"
    ERROR = "error"


class RAGResponse(BaseModel):
    """Antwort vom RAG-Service."""
    session_id: str
    request_id: Optional[str] = None
    status: Status = Field(..., description="Fehlerbehandlung für den Prototyp.")
    answer: Optional[str] = None
    error_message: Optional[str] = None
    sources: Optional[List[str]] = None


class PersonaPlexAgentTextEvent(BaseModel):
    """Text, den der Agent sprechen soll."""
    session_id: str
    agent_text: str
    interruptible: bool = Field(True, description="Soll der Agent stoppen, wenn der User spricht?")
