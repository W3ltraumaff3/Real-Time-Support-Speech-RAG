import sys
import uuid
from datetime import datetime
from ingest import ingest
from models import PersonaPlexUserTextEvent
from rag_service import RAGService
from agent import PersonaPlexAgent

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 main.py <url_to_scrape> [--interactive]")
        print("Example: python3 main.py https://example.com")
        return

    target_url = sys.argv[1]
    interactive = "--interactive" in sys.argv

    # 1. Ingestion
    print(f"--- Ingesting data from {target_url} ---")
    ingest(target_url, max_pages=10)
    print("--- Ingestion complete ---\n")

    # 2. Initialization
    rag_service = RAGService()
    agent = PersonaPlexAgent(rag_service)
    session_id = str(uuid.uuid4())

    if interactive:
        print("Chat started. Type 'exit' to quit.")
        while True:
            try:
                user_input = input("User: ")
                if user_input.lower() in ["exit", "quit"]:
                    break

                user_event = PersonaPlexUserTextEvent(
                    session_id=session_id,
                    message_id=str(uuid.uuid4()),
                    timestamp=datetime.now(),
                    user_text=user_input
                )

                agent_event = agent.handle_user_event(user_event)
                print(f"Agent: {agent_event.agent_text}\n")
            except KeyboardInterrupt:
                break
    else:
        # Demo mode
        queries = ["What is the topic of this website?", "Can you summarize the main content?"]
        for query in queries:
            print(f"User: {query}")
            user_event = PersonaPlexUserTextEvent(
                session_id=session_id,
                message_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                user_text=query
            )
            agent_event = agent.handle_user_event(user_event)
            print(f"Agent: {agent_event.agent_text}\n")

if __name__ == "__main__":
    main()
