import os
import uuid
import pickle
from pathlib import Path
from typing import Any

from smolagents.tools import Tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

PERSIST_DIR = "vectorstore/chroma_db"
DOCSTORE_PATH = "vectorstore/docstore.pkl"


def get_vectorstore():
    """Load or create the ChromaDB vectorstore."""
    Path("vectorstore").mkdir(exist_ok=True)
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return Chroma(
        collection_name="research_papers",
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIR,
    )


def load_docstore() -> dict:
    if Path(DOCSTORE_PATH).exists():
        with open(DOCSTORE_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_docstore(store: dict):
    Path("vectorstore").mkdir(exist_ok=True)
    with open(DOCSTORE_PATH, "wb") as f:
        pickle.dump(store, f)


class IngestPapersTool(Tool):
    name = "ingest_papers"
    description = (
        "Ingests one or more PDF research papers into the vector database so they "
        "can be searched later. Call this whenever the user uploads new PDF files. "
        "Pass a list of file paths."
    )
    inputs = {
        "file_paths": {
            "type": "any",
            "description": "A list of absolute or relative paths to PDF files to ingest.",
        }
    }
    output_type = "string"

    def forward(self, file_paths: Any) -> str:
        if isinstance(file_paths, str):
            file_paths = [file_paths]

        vectorstore = get_vectorstore()
        docstore = load_docstore()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )

        ingested = []
        skipped = []

        for path in file_paths:
            path = str(path).strip()
            if not os.path.exists(path):
                skipped.append(f"{path} (not found)")
                continue

            filename = os.path.basename(path)

            # Skip if already ingested
            if any(filename in v for v in docstore.values() if isinstance(v, str)):
                skipped.append(f"{filename} (already ingested)")
                continue

            try:
                loader = PyPDFLoader(path)
                pages = loader.load()
                chunks = splitter.split_documents(pages)

                for chunk in chunks:
                    doc_id = str(uuid.uuid4())
                    chunk.metadata["doc_id"] = doc_id
                    chunk.metadata["source_file"] = filename

                    # Store summary doc in vectorstore
                    summary_doc = Document(
                        page_content=chunk.page_content,
                        metadata={"doc_id": doc_id, "source_file": filename},
                    )
                    vectorstore.add_documents([summary_doc])
                    docstore[doc_id] = chunk.page_content

                ingested.append(f"{filename} ({len(chunks)} chunks)")

            except Exception as e:
                skipped.append(f"{filename} (error: {str(e)})")

        save_docstore(docstore)

        result = []
        if ingested:
            result.append(f"✅ Ingested: {', '.join(ingested)}")
        if skipped:
            result.append(f"⚠️ Skipped: {', '.join(skipped)}")
        if not result:
            result.append("No files processed.")

        return "\n".join(result)