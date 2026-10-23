from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List, Dict
import os
import shutil
import tempfile

from core.retrieval_augmented_generation.query_processor import QueryProcessor
from core.retrieval_augmented_generation.retriever import Retriever
from core.retrieval_augmented_generation.context_builder import ContextBuilder
from core.config import LLM_MODEL, VLM_MODEL
from db.session_manager import SessionManager


app = FastAPI(title="Agriculture RAG System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG components once at server startup
query_processor = QueryProcessor(vlm_model=VLM_MODEL)
retriever = Retriever(llm_model=LLM_MODEL)
context_builder = ContextBuilder(llm_model=LLM_MODEL)

session_manager = SessionManager()
session_manager.init_db()


@app.post("/api/v1/ask")
async def ask_question(
        query: str = Form(...),
        image: Optional[UploadFile] = File(None),
        location: str = Form("Скопје"),
        session_id: Optional[str] = Form(None)  # Receive optional session_id

):
    temp_img_path = None

    if not session_id:
        session_id = session_manager.create_session(location=location)

    chat_history = session_manager.get_history(session_id, limit=5)

    # 1. Handle uploaded image if present
    if image is not None:
        # File type validation
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(
                status_code=400,
                detail="Неважечки формат на слика. Дозволени се само JPEG, PNG и WEBP."
            )

        # Safe storage in a temporary directory
        try:
            suffix = os.path.splitext(image.filename)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                shutil.copyfileobj(image.file, temp_file)
                temp_img_path = temp_file.name
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Неуспешно зачувување на сликата: {str(e)}"
            )

    try:
        # 2. Phase 1: VLM Processing and Target Keyword Extraction
        original_q, img_desc, weighted_phrases = query_processor.process(query, img_path=temp_img_path)

        # 3. Phase 2: Similarity Vector Database Search (with HyDE & Keywords)
        ranked_results = retriever.retrieve(original_q, weighted_phrases)

        if not ranked_results:
            return {
                "session_id": session_id,
                "query": original_q,
                "answer": "Се извинувам, но не успеав да најдам релевантни информации во базата на знаење за ова прашање.",
                "routed_to_vlm": image is not None,
                "sources": []
            }

        # 4. Phase 3: Context Building & Final LLM Answer Generation
        final_answer = context_builder.generate_final_answer(
            query=original_q,
            top_k_docs=ranked_results,
            history=chat_history,
            parcel_location=location
        )

        session_manager.add_message(session_id, "user", original_q)
        session_manager.add_message(session_id, "assistant", final_answer)

        # Format list of context sources used
        sources = []
        for i, (score, doc) in enumerate(ranked_results):
            sources.append({
                "index": i + 1,
                "source": doc.metadata.get("source", "Непознат извор"),
                "score": round(float(score), 4),
                "content_preview": doc.page_content[:200].strip() + "..."
            })

        return {
            "session_id": session_id,
            "query": original_q,
            "answer": final_answer,
            "routed_to_vlm": image is not None,
            "image_description": img_desc,
            "extracted_keywords": [{"term": k, "weight": v} for k, v in weighted_phrases.items()],
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Процесирањето на прашањето претрпе грешка: {str(e)}"
        )

    finally:
        # Safe cleanup of temp files
        if temp_img_path and os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except Exception:
                pass