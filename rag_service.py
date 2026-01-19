from models import RAGRequest, RAGResponse, Status

class RAGService:
    def process_request(self, request: RAGRequest) -> RAGResponse:
        """
        Simuliert den RAG-Prozess: Abfrage einer Wissensdatenbank und Generierung einer Antwort.
        """
        # In einem echten System würde hier eine Vektordatenbank und ein LLM abgefragt werden.
        # Für diesen Prototyp geben wir eine simulierte Antwort zurück.

        if "error" in request.question.lower():
            return RAGResponse(
                session_id=request.session_id,
                request_id=request.request_id,
                status=Status.ERROR,
                error_message="Simulated error in RAG service."
            )

        return RAGResponse(
            session_id=request.session_id,
            request_id=request.request_id,
            status=Status.SUCCESS,
            answer=f"Dies ist eine simulierte Antwort auf: '{request.question}'",
            sources=["mock_source_1", "mock_source_2"]
        )
