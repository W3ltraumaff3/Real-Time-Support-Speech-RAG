from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class PersonaPlexUserTextEvent(BaseModel):
    """Incoming transcript from the user."""
    session_id: str
    message_id: Optional[str] = Field(None, description="UUID for tracking")
    timestamp: Optional[datetime] = None
    user_text: str


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class HistoryItem(BaseModel):
    role: Role
    content: str


class RAGRequest(BaseModel):
    """Request to the RAG service."""
    session_id: str
    request_id: Optional[str] = Field(None, description="Reference to the message_id of the event")
    question: str
    system_instruction: Optional[str] = Field(
        None, description="Optional: Instruction for the style (e.g., 'Answer briefly') to match the persona."
    )
    history: Optional[List[HistoryItem]] = None


class Status(str, Enum):
    SUCCESS = "success"
    ERROR = "error"


class RAGResponse(BaseModel):
    """Response from the RAG service."""
    session_id: str
    request_id: Optional[str] = None
    status: Status = Field(..., description="Error handling for the prototype.")
    answer: Optional[str] = None
    error_message: Optional[str] = None
    sources: Optional[List[str]] = None


class PersonaPlexAgentTextEvent(BaseModel):
    """Text that the agent should speak."""
    session_id: str
    agent_text: str
    interruptible: bool = Field(True, description="Should the agent stop if the user speaks?")
