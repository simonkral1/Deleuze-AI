from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from pathlib import Path
import shutil
from .observability import configure_logging
from .rag.deleuze_rag import DeleuzeRAG
from typing import List, Optional
import uuid
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import logging

configure_logging()
app = FastAPI(title="Deleuze RAG API")
rag = DeleuzeRAG()
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class Question(BaseModel):
    text: str
    conversation_id: Optional[str] = None
    books: Optional[List[str]] = None
    chunks: Optional[int] = 20

@app.post("/upload-pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and ingest a PDF file."""
    # Save the uploaded file
    upload_dir = Path("uploads")
    upload_dir.mkdir(exist_ok=True)
    
    file_path = upload_dir / file.filename
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Ingest the PDF
    rag.ingest_pdf(str(file_path))
    
    return {"message": f"Successfully ingested {file.filename}"}

@app.get("/")
async def chat_ui():
    chat_path = STATIC_DIR / "chat.html"
    if not chat_path.exists():
        return {"message": "Chat interface not found. Ensure static/chat.html is present."}
    return FileResponse(chat_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    icon_path = STATIC_DIR / "favicon.ico"
    if icon_path.exists():
        return FileResponse(icon_path)
    return Response(status_code=204)

@app.post("/ask/")
async def ask_question(question: Question):
    """Ask a question about Deleuze's works with optional session continuity."""
    conv_id = question.conversation_id or str(uuid.uuid4())
    answer_text, citations, thinking, quotes, search_terms, passages = rag.answer_question(
        question.text,
        n_results=question.chunks or 20,
        target_books=question.books,
        conversation_id=conv_id,
    )
    return {
        "conversation_id": conv_id,
        "answer": answer_text,
        "citations": citations,
        "thinking": thinking or "",
        "quotes": quotes or [],
        "search_terms": (search_terms or [])[:12],
        "passages": passages or [],
    }

@app.post("/plan/")
async def plan_terms(question: Question):
    """Return planned search terms and matched concepts quickly for live display."""
    conv_id = question.conversation_id or str(uuid.uuid4())
    # Run planner only
    plan = rag.query_planner.plan(
        question.text,
        previous_queries=[],
        extra_seed_terms=question.books or [],
    )
    try:
        rag.logger.info("Live plan terms (up to 20): %s", plan.search_terms[:20])
        rag.logger.info("Live matched concepts: %s", plan.matched_concepts)
    except Exception:
        pass
    # Store minimal retrieval state for continuity
    rag.session_store.append_message(conv_id, role="user", content=question.text)
    rag.session_store.update_retrieval_state(
        conv_id,
        queries=plan.search_terms,
        target_books=question.books or [],
    )
    # Build concept glossary entries for UI
    return {
        "conversation_id": conv_id,
        "search_terms": plan.search_terms[:20],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 
