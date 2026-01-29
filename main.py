from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import List
import time
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# -----------------------------
# App initialization
# -----------------------------
app = FastAPI(title="RAG-Based QA System")

# -----------------------------
# Global in-memory storage
# -----------------------------
documents: List[str] = []
embeddings = None
faiss_index = None

# -----------------------------
# Models
# -----------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Simple rate limiting
# -----------------------------
REQUEST_LIMIT = 10
TIME_WINDOW = 60  # seconds
request_log = {}

def rate_limit(client_id: str):
    now = time.time()
    times = request_log.get(client_id, [])
    times = [t for t in times if now - t < TIME_WINDOW]

    if len(times) >= REQUEST_LIMIT:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    times.append(now)
    request_log[client_id] = times

# -----------------------------
# Utilities
# -----------------------------
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def read_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(file_bytes)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

def index_document(text: str):
    global embeddings, faiss_index, documents

    chunks = chunk_text(text)
    chunk_embeddings = embedder.encode(chunks)

    if faiss_index is None:
        dim = chunk_embeddings.shape[1]
        faiss_index = faiss.IndexFlatL2(dim)
        embeddings = chunk_embeddings
        faiss_index.add(chunk_embeddings)
    else:
        embeddings = np.vstack((embeddings, chunk_embeddings))
        faiss_index.add(chunk_embeddings)

    documents.extend(chunks)
    return len(chunks)

# -----------------------------
# Schemas
# -----------------------------
class Query(BaseModel):
    question: str

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def root():
    return {"message": "RAG API running clean"}

@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    if not (file.filename.endswith(".txt") or file.filename.endswith(".pdf")):
        raise HTTPException(status_code=400, detail="Only TXT and PDF supported")

    file_bytes = await file.read()

    if file.filename.endswith(".pdf"):
        text = read_pdf(file_bytes)
    else:
        text = file_bytes.decode("utf-8")

    background_tasks.add_task(index_document, text)

    return {
        "filename": file.filename,
        "status": "ingestion started (background)",
        "characters": len(text)
    }

@app.post("/ask")
def ask_question(query: Query):
    rate_limit("local_user")

    if faiss_index is None or not documents:
        raise HTTPException(status_code=400, detail="No documents indexed")

    question_embedding = embedder.encode([query.question])
    distances, indices = faiss_index.search(question_embedding, k=3)

    retrieved_chunks = [documents[i] for i in indices[0]]
    context = " ".join(retrieved_chunks)

    # Simple generative step (extractive + formatted)
    answer = (
        f"Based on the uploaded documents, here is the answer:\n\n{context}"
    )

    return {
        "question": query.question,
        "answer": answer,
        "similarity_score": float(1 / (1 + distances[0][0]))
    }
