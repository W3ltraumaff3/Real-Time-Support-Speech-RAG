from models import RAGRequest, RAGResponse, Status
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
import os

class RAGService:
    def __init__(self, db_path: str = "./chroma_db"):
        self.db_path = db_path
        # Local embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        if os.path.exists(db_path):
            self.vectorstore = Chroma(
                persist_directory=db_path,
                embedding_function=self.embeddings
            )
        else:
            self.vectorstore = None

        # Using the specified Ollama instance
        self.llm = OllamaLLM(
            model="gpt-oss-120b",
            base_url="http://192.168.123.75:11434"
        )

    def process_request(self, request: RAGRequest) -> RAGResponse:
        """
        Real RAG process: Query ChromaDB and generate an answer via Ollama.
        """
        if not self.vectorstore:
            return RAGResponse(
                session_id=request.session_id,
                request_id=request.request_id,
                status=Status.ERROR,
                error_message="Vector database not found at ./chroma_db. Please run ingestion first."
            )

        try:
            # Retriever Setup
            retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

            # 1. Retrieve
            docs = retriever.invoke(request.question)
            context_text = "\n\n".join([d.page_content for d in docs])
            sources = list(set([doc.metadata.get("source", "unknown") for doc in docs]))

            # 2. Augment & Generate
            system_inst = request.system_instruction or "You are a helpful assistant. Answer based on the provided context."

            prompt = f"""System: {system_inst}

Context:
{context_text}

Question: {request.question}

Answer:"""

            # Execute query
            answer = self.llm.invoke(prompt)

            return RAGResponse(
                session_id=request.session_id,
                request_id=request.request_id,
                status=Status.SUCCESS,
                answer=answer,
                sources=sources
            )
        except Exception as e:
            return RAGResponse(
                session_id=request.session_id,
                request_id=request.request_id,
                status=Status.ERROR,
                error_message=f"Error during RAG processing: {str(e)}"
            )
