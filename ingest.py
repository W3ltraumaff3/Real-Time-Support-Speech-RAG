from scraper import WebScraper
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

def ingest(url: str, db_path: str = "./chroma_db", max_pages: int = 10):
    print(f"Starting ingestion for {url}")

    # 1. Scrape
    scraper = WebScraper(url)
    pages_content = scraper.scrape(max_pages=max_pages)

    if not pages_content:
        print("No content found to ingest.")
        return

    # 2. Process text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    documents = []
    metadata = []

    for page in pages_content:
        chunks = text_splitter.split_text(page["text"])
        for chunk in chunks:
            documents.append(chunk)
            metadata.append({"source": page["url"]})

    print(f"Split into {len(documents)} chunks.")

    # 3. Store in Chroma
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Ensure directory exists
    if not os.path.exists(db_path):
        os.makedirs(db_path)

    vectorstore = Chroma.from_texts(
        texts=documents,
        embedding=embeddings,
        metadatas=metadata,
        persist_directory=db_path
    )

    print(f"Stored in Chroma at {db_path}")
    return vectorstore

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target_url = sys.argv[1]
        ingest(target_url)
    else:
        print("Usage: python3 ingest.py <url>")
