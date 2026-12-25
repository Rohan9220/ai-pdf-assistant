import os
import json
import uuid
import tempfile
import io
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.storage import (
    upload_pdf_to_storage,
    download_pdf_from_storage,
    delete_pdf_from_storage
)

from backend.database import (
    get_connection,
    initialize_database,
    save_suggested_questions,
    get_saved_suggested_questions,
    save_answer_feedback
)

from backend.chunking import chunk_text
from backend.retrieval import create_vector_store

from backend.rag import (
    ask_pdf_question,
    ask_pdf_question_stream
)

from backend.pdf_extraction import extract_pdf_content

from backend.generation import (
    generate_pdf_summary,
    generate_suggested_questions
)


# =====================================================
# INITIALIZE APP
# =====================================================

app = FastAPI(
    title="AI PDF Assistant API",
    description="AI-powered PDF assistant with RAG and multi-document chat",
    version="1.0.0"
)


# =====================================================
# FRIENDLY AI API ERROR HANDLING
# =====================================================

@app.exception_handler(RuntimeError)
async def handle_ai_runtime_error(request: Request, exc: RuntimeError):

    error_message = str(exc)

    if "All configured Groq models" in error_message:

        return JSONResponse(
            status_code=503,
            content={
                "error": "AI Service Temporarily Unavailable",
                "message": (
                    "AI request limits have been reached. "
                    "Please try again later."
                )
            }
        )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "Something went wrong while processing your request."
        }
    )


# =====================================================
# DATABASE STARTUP INITIALIZATION
# =====================================================

@app.on_event("startup")
def startup_initialize_database():

    print(
        "STARTUP: Beginning PostgreSQL initialization...",
        flush=True
    )

    initialize_database()

    print(
        "STARTUP: PostgreSQL initialization completed.",
        flush=True
    )

    print(
        "STARTUP: Beginning chat-document backfill...",
        flush=True
    )

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO chat_documents
            (
                chat_id,
                document_id
            )

            SELECT
                chat_id,
                document_id

            FROM chats

            ON CONFLICT (chat_id, document_id)
            DO NOTHING
        """)

        conn.commit()

    except Exception:

        conn.rollback()
        raise

    finally:

        conn.close()

    print(
        "STARTUP: Chat-document backfill completed.",
        flush=True
    )

    print(
        "STARTUP: AI PDF Assistant initialization complete.",
        flush=True
    )


# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://ai-pdf-assistant-sigma.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# REQUEST MODELS
# =====================================================

class Question(BaseModel):
    question: str
    document_id: str
    chat_id: str


class RenameChat(BaseModel):
    title: str


class MultiDocumentChat(BaseModel):
    document_ids: list[str]


class SuggestedQuestionsRequest(BaseModel):
    previous_questions: list[str] = Field(
        default_factory=list
    )


class AnswerFeedbackRequest(BaseModel):
    chat_id: str
    message_id: int
    feedback: str


# =====================================================
# HOME
# =====================================================

@app.get("/")
def home():

    return {
        "message": "AI PDF Assistant API is running"
    }


# =====================================================
# 1. UPLOAD PDF
# =====================================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    conn = None
    temp_pdf_path = None
    storage_path = None

    try:

        contents = await file.read()

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty."
            )

        document_id = str(uuid.uuid4())

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp_pdf:

            temp_pdf.write(contents)
            temp_pdf_path = temp_pdf.name

        pages = extract_pdf_content(temp_pdf_path)

        chunks = chunk_text(pages)

        if not chunks:

            raise HTTPException(
                status_code=400,
                detail="No readable content found in PDF."
            )

        embeddings = create_vector_store(chunks)

        storage_path = upload_pdf_to_storage(
            temp_pdf_path,
            document_id
        )

        conn = get_connection()

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO documents
            (
                document_id,
                filename,
                total_pages,
                total_chunks,
                filepath
            )
            VALUES (%s, %s, %s, %s, %s)
        """, (
            document_id,
            file.filename,
            len(pages),
            len(chunks),
            storage_path
        ))

        chunk_data = []

        for chunk, embedding in zip(chunks, embeddings):

            chunk_data.append((
                document_id,
                chunk["page"],
                chunk["text"],
                json.dumps(embedding.tolist())
            ))

        cursor.executemany("""
            INSERT INTO chunks
            (
                document_id,
                page,
                text,
                embedding
            )
            VALUES (%s, %s, %s, %s)
        """, chunk_data)

        conn.commit()

        return {
            "message": "PDF uploaded successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": len(pages),
            "total_chunks": len(chunks)
        }

    except HTTPException:

        raise

    except Exception as e:

        if conn:

            conn.rollback()

        if storage_path:

            try:

                delete_pdf_from_storage(storage_path)

            except Exception:

                pass

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if conn:

            conn.close()

        if temp_pdf_path and os.path.exists(temp_pdf_path):

            os.remove(temp_pdf_path)


# =====================================================
# 2. CREATE CHAT
# =====================================================

@app.post("/documents/{document_id}/chats")
def create_chat(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT document_id
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        chat_id = str(uuid.uuid4())

        cursor.execute("""
            INSERT INTO chats
            (
                chat_id,
                document_id,
                title
            )
            VALUES (%s, %s, %s)
        """, (
            chat_id,
            document_id,
            "New Chat"
        ))

        cursor.execute("""
            INSERT INTO chat_documents
            (
                chat_id,
                document_id
            )
            VALUES (%s, %s)
            ON CONFLICT (chat_id, document_id)
            DO NOTHING
        """, (
            chat_id,
            document_id
        ))

        conn.commit()

        return {
            "chat_id": chat_id,
            "document_id": document_id,
            "title": "New Chat"
        }

    finally:

        conn.close()


# =====================================================
# 3. CREATE CHAT WITH MULTIPLE DOCUMENTS
# =====================================================

@app.post("/chats/multi-document")
def create_multi_document_chat(data: MultiDocumentChat):

    document_ids = list(dict.fromkeys(data.document_ids))

    if not document_ids:

        raise HTTPException(
            status_code=400,
            detail="Select at least one PDF."
        )

    conn = get_connection()

    try:

        cursor = conn.cursor()

        placeholders = ",".join(
            "%s" for _ in document_ids
        )

        cursor.execute(
            f"""
            SELECT document_id
            FROM documents
            WHERE document_id IN ({placeholders})
            """,
            document_ids
        )

        found_documents = cursor.fetchall()

        if len(found_documents) != len(document_ids):

            raise HTTPException(
                status_code=404,
                detail="One or more documents were not found."
            )

        chat_id = str(uuid.uuid4())

        cursor.execute("""
            INSERT INTO chats
            (
                chat_id,
                document_id,
                title
            )
            VALUES (%s, %s, %s)
        """, (
            chat_id,
            document_ids[0],
            "New Chat"
        ))

        for document_id in document_ids:

            cursor.execute("""
                INSERT INTO chat_documents
                (
                    chat_id,
                    document_id
                )
                VALUES (%s, %s)
            """, (
                chat_id,
                document_id
            ))

        conn.commit()

        return {
            "chat_id": chat_id,
            "document_ids": document_ids,
            "title": "New Chat"
        }

    finally:

        conn.close()


# =====================================================
# 4. GET ALL CHATS FOR A DOCUMENT
# =====================================================

@app.get("/documents/{document_id}/chats")
def get_chats(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                c.chat_id,
                c.document_id,
                c.title,
                COUNT(m.id) AS message_count

            FROM chats c

            JOIN chat_documents cd
            ON c.chat_id = cd.chat_id

            LEFT JOIN messages m
            ON c.chat_id = m.chat_id

            WHERE cd.document_id = %s

            GROUP BY
                c.chat_id,
                c.document_id,
                c.title

            ORDER BY c.chat_id DESC
        """, (document_id,))

        chats = [
            dict(row)
            for row in cursor.fetchall()
        ]

        return {
            "chats": chats
        }

    finally:

        conn.close()


# =====================================================
# 5. GET CHAT HISTORY
# =====================================================

@app.get("/chats/{chat_id}")
def get_chat(chat_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM chats
            WHERE chat_id = %s
        """, (chat_id,))

        chat = cursor.fetchone()

        if not chat:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        cursor.execute("""
            SELECT document_id
            FROM chat_documents
            WHERE chat_id = %s
        """, (chat_id,))

        document_ids = [
            row["document_id"]
            for row in cursor.fetchall()
        ]

        primary_id = chat["document_id"]

        if primary_id in document_ids:

            document_ids.remove(primary_id)

        document_ids.insert(0, primary_id)

        if document_ids:

            placeholders = ",".join(
                "%s" for _ in document_ids
            )

            cursor.execute(
                f"""
                SELECT
                    document_id,
                    filename,
                    total_pages,
                    total_chunks

                FROM documents

                WHERE document_id IN ({placeholders})
                """,
                document_ids
            )

            linked_documents = [
                dict(row)
                for row in cursor.fetchall()
            ]

        else:

            linked_documents = []

        cursor.execute("""
            SELECT
                m.id,
                m.role,
                m.content,
                m.sources,
                m.retrieval_quality,
                m.grounding,
                f.feedback

            FROM messages m

            LEFT JOIN answer_feedback f
            ON f.message_id = m.id

            WHERE m.chat_id = %s

            ORDER BY m.id
        """, (chat_id,))

        history = []

        for row in cursor.fetchall():

            history.append({
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(row["sources"])
                if row["sources"]
                else [],
                "feedback": row["feedback"],
                "retrievalQuality": json.loads(
                    row["retrieval_quality"]
                ) if row["retrieval_quality"] else None,
                "grounding": json.loads(
                    row["grounding"]
                ) if row["grounding"] else None
            })

        return {
            "chat_id": chat["chat_id"],
            "document_id": primary_id,
            "document_ids": document_ids,
            "documents": linked_documents,
            "title": chat["title"],
            "history": history
        }

    finally:

        conn.close()


# =====================================================
# 6. ASK QUESTION - MULTIPLE PDF SUPPORT
# =====================================================

@app.post("/ask")
def ask_question(data: Question):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT chat_id
            FROM chats
            WHERE chat_id = %s
        """, (data.chat_id,))

        chat = cursor.fetchone()

        if not chat:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        cursor.execute("""
            SELECT
                c.page,
                c.text,
                c.embedding,
                c.document_id,
                d.filename

            FROM chunks c

            JOIN documents d
            ON c.document_id = d.document_id

            JOIN chat_documents cd
            ON cd.document_id = c.document_id

            WHERE cd.chat_id = %s

            ORDER BY c.id
        """, (data.chat_id,))

        rows = cursor.fetchall()

        if not rows:

            raise HTTPException(
                status_code=404,
                detail="No chunks found."
            )

        chunks = []
        embeddings = []

        for row in rows:

            chunks.append({
                "page": row["page"],
                "text": row["text"],
                "document_id": row["document_id"],
                "filename": row["filename"]
            })

            embeddings.append(
                json.loads(row["embedding"])
            )

        embeddings = np.array(embeddings)

        cursor.execute("""
            SELECT role, content
            FROM messages
            WHERE chat_id = %s
            ORDER BY id
        """, (data.chat_id,))

        history = [
            {
                "role": row["role"],
                "content": row["content"]
            }
            for row in cursor.fetchall()
        ]

    finally:

        conn.close()

    try:

        result = ask_pdf_question(
            data.question,
            chunks,
            embeddings,
            history
        )

        answer = result["answer"]
        sources = result.get("sources", [])
        retrieval_quality = result.get("retrieval_quality")
        grounding = result.get("grounding")

        conn = get_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO messages
                (
                    chat_id,
                    role,
                    content,
                    sources
                )
                VALUES (%s, %s, %s, %s)
            """, (
                data.chat_id,
                "user",
                data.question,
                None
            ))

            cursor.execute("""
                INSERT INTO messages
                (
                    chat_id,
                    role,
                    content,
                    sources,
                    retrieval_quality,
                    grounding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                data.chat_id,
                "assistant",
                answer,
                json.dumps(sources, default=str),
                json.dumps(retrieval_quality)
                if retrieval_quality else None,
                json.dumps(grounding)
                if grounding else None
            ))

            cursor.execute("""
                UPDATE chats
                SET title = %s
                WHERE chat_id = %s
                AND title = 'New Chat'
            """, (
                data.question[:40],
                data.chat_id
            ))

            conn.commit()

        finally:

            conn.close()

        return {
            "question": data.question,
            "answer": answer,
            "sources": sources,
            "retrievalQuality": retrieval_quality,
            "grounding": grounding
        }

    except HTTPException:

        raise

    except RuntimeError as e:

        if "All configured Groq models" in str(e):

            raise HTTPException(
                status_code=503,
                detail={
                    "error": "AI Service Temporarily Unavailable",
                    "message": (
                        "AI request limits have been reached. "
                        "Please try again later."
                    )
                }
            )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================================
# 7. CLEAR CHAT HISTORY
# =====================================================

@app.delete("/chats/{chat_id}/history")
def clear_chat_history(chat_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT chat_id
            FROM chats
            WHERE chat_id = %s
        """, (chat_id,))

        if not cursor.fetchone():

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        cursor.execute("""
            DELETE FROM messages
            WHERE chat_id = %s
        """, (chat_id,))

        cursor.execute("""
            UPDATE chats
            SET title = 'New Chat'
            WHERE chat_id = %s
        """, (chat_id,))

        conn.commit()

        return {
            "message": "Chat history cleared successfully"
        }

    finally:

        conn.close()


# =====================================================
# 8. RENAME CHAT
# =====================================================

@app.put("/chats/{chat_id}/rename")
def rename_chat(chat_id: str, data: RenameChat):

    title = data.title.strip()

    if not title:

        raise HTTPException(
            status_code=400,
            detail="Chat title cannot be empty."
        )

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            UPDATE chats
            SET title = %s
            WHERE chat_id = %s
        """, (
            title,
            chat_id
        ))

        updated = cursor.rowcount

        conn.commit()

        if updated == 0:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        return {
            "message": "Chat renamed successfully",
            "chat_id": chat_id,
            "title": title
        }

    finally:

        conn.close()


# =====================================================
# 9. DELETE CHAT
# =====================================================

@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            DELETE FROM chats
            WHERE chat_id = %s
        """, (chat_id,))

        deleted = cursor.rowcount

        conn.commit()

        if deleted == 0:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        return {
            "message": "Chat deleted successfully"
        }

    finally:

        conn.close()


# =====================================================
# 10. GET ALL DOCUMENTS
# =====================================================

@app.get("/documents")
def get_documents():

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM documents
            ORDER BY document_id DESC
        """)

        documents = [
            dict(row)
            for row in cursor.fetchall()
        ]

        return {
            "documents": documents
        }

    finally:

        conn.close()


# =====================================================
# 11. SERVE ORIGINAL PDF
# =====================================================

@app.get("/documents/{document_id}/file")
def get_document_file(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT filename, filepath
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

    finally:

        conn.close()

    if not document:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    storage_path = document["filepath"]

    if not storage_path:

        raise HTTPException(
            status_code=404,
            detail="Original PDF is not stored for this document."
        )

    try:

        pdf_bytes = download_pdf_from_storage(storage_path)

    except Exception:

        raise HTTPException(
            status_code=404,
            detail="Original PDF could not be found in cloud storage."
        )

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'inline; filename="{document["filename"]}"'
            )
        }
    )


# =====================================================
# 12. GET DOCUMENT DETAILS
# =====================================================

@app.get("/documents/{document_id}")
def get_document(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        return dict(document)

    finally:

        conn.close()


# =====================================================
# 13. DELETE DOCUMENT
# =====================================================

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    conn = get_connection()

    storage_path = None

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT filepath
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        existing_document = cursor.fetchone()

        if not existing_document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        storage_path = existing_document["filepath"]

        cursor.execute("""
            DELETE FROM documents
            WHERE document_id = %s
        """, (document_id,))

        conn.commit()

    finally:

        conn.close()

    if storage_path:

        try:

            delete_pdf_from_storage(storage_path)

        except Exception as e:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Document was deleted from the database, but its PDF "
                    f"could not be removed from cloud storage: {e}"
                )
            )

    return {
        "message": "Document deleted successfully"
    }


# =====================================================
# 14. GENERATE PDF SUMMARY
# =====================================================

@app.post("/documents/{document_id}/summary")
def generate_summary(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT filename
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        cursor.execute("""
            SELECT text
            FROM chunks
            WHERE document_id = %s
            ORDER BY id
        """, (document_id,))

        rows = cursor.fetchall()

        if not rows:

            raise HTTPException(
                status_code=404,
                detail="No content found in this PDF."
            )

        context = "\n\n".join(
            row["text"]
            for row in rows
        )

        summary = generate_pdf_summary(context)

        return {
            "document_id": document_id,
            "filename": document["filename"],
            "summary": summary
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        conn.close()


# =====================================================
# 15. GET SUGGESTED QUESTIONS
# =====================================================

@app.get("/documents/{document_id}/suggested-questions")
def get_suggested_questions(document_id: str):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT filename
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        cursor.execute("""
            SELECT text
            FROM chunks
            WHERE document_id = %s
            ORDER BY id
        """, (document_id,))

        rows = cursor.fetchall()

        if not rows:

            raise HTTPException(
                status_code=404,
                detail="No content found in this PDF."
            )

        context = "\n\n".join(
            row["text"]
            for row in rows
        )

        saved_questions = get_saved_suggested_questions(
            document_id
        )

        if saved_questions:

            questions = saved_questions[-5:]

        else:

            questions = generate_suggested_questions(
                context
            )

            save_suggested_questions(
                document_id,
                questions
            )

        return {
            "document_id": document_id,
            "filename": document["filename"],
            "suggested_questions": questions
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        conn.close()


# =====================================================
# 16. REGENERATE SUGGESTED QUESTIONS
# =====================================================

@app.post("/documents/{document_id}/suggested-questions")
def regenerate_suggested_questions(
    document_id: str,
    data: SuggestedQuestionsRequest
):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT filename
            FROM documents
            WHERE document_id = %s
        """, (document_id,))

        document = cursor.fetchone()

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        cursor.execute("""
            SELECT text
            FROM chunks
            WHERE document_id = %s
            ORDER BY id
        """, (document_id,))

        rows = cursor.fetchall()

        if not rows:

            raise HTTPException(
                status_code=404,
                detail="No content found in this PDF."
            )

        context = "\n\n".join(
            row["text"]
            for row in rows
        )

        saved_questions = get_saved_suggested_questions(
            document_id
        )

        all_previous_questions = list(
            dict.fromkeys(
                saved_questions + data.previous_questions
            )
        )

        questions = generate_suggested_questions(
            context,
            all_previous_questions
        )

        save_suggested_questions(
            document_id,
            questions
        )

        return {
            "document_id": document_id,
            "filename": document["filename"],
            "suggested_questions": questions
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        conn.close()


# =====================================================
# 17. ASK QUESTION - STREAMING RESPONSE
# =====================================================

@app.post("/ask-stream")
def ask_question_stream(data: Question):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT chat_id
            FROM chats
            WHERE chat_id = %s
        """, (data.chat_id,))

        chat = cursor.fetchone()

        if not chat:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        cursor.execute("""
            SELECT
                c.page,
                c.text,
                c.embedding,
                c.document_id,
                d.filename

            FROM chunks c

            JOIN documents d
            ON c.document_id = d.document_id

            JOIN chat_documents cd
            ON cd.document_id = c.document_id

            WHERE cd.chat_id = %s

            ORDER BY c.id
        """, (data.chat_id,))

        rows = cursor.fetchall()

        if not rows:

            raise HTTPException(
                status_code=404,
                detail="No chunks found."
            )

        chunks = []
        embeddings = []

        for row in rows:

            chunks.append({
                "page": row["page"],
                "text": row["text"],
                "document_id": row["document_id"],
                "filename": row["filename"]
            })

            embeddings.append(
                json.loads(row["embedding"])
            )

        embeddings = np.array(embeddings)

        cursor.execute("""
            SELECT role, content
            FROM messages
            WHERE chat_id = %s
            ORDER BY id
        """, (data.chat_id,))

        history = [
            {
                "role": row["role"],
                "content": row["content"]
            }
            for row in cursor.fetchall()
        ]

    finally:

        conn.close()

    def stream_response():

        answer_parts = []
        sources = []
        retrieval_quality = None
        grounding = None

        try:

            for event in ask_pdf_question_stream(
                data.question,
                chunks,
                embeddings,
                history
            ):

                if event["type"] == "answer":

                    answer_parts.append(
                        event["content"]
                    )

                    yield (
                        "data: "
                        + json.dumps(event)
                        + "\n\n"
                    )

                elif event["type"] == "quality":

                    retrieval_quality = event["content"]

                    yield (
                        "data: "
                        + json.dumps(event)
                        + "\n\n"
                    )

                elif event["type"] == "sources":

                    sources = event["content"]

                    yield (
                        "data: "
                        + json.dumps(event, default=str)
                        + "\n\n"
                    )

                elif event["type"] == "grounding":

                    grounding = event["content"]

                    yield (
                        "data: "
                        + json.dumps(event)
                        + "\n\n"
                    )

                elif event["type"] == "done":

                    answer = "".join(answer_parts)

                    conn = get_connection()

                    try:

                        cursor = conn.cursor()

                        cursor.execute("""
                            INSERT INTO messages
                            (
                                chat_id,
                                role,
                                content,
                                sources
                            )
                            VALUES (%s, %s, %s, %s)
                        """, (
                            data.chat_id,
                            "user",
                            data.question,
                            None
                        ))

                        cursor.execute("""
                            INSERT INTO messages
                            (
                                chat_id,
                                role,
                                content,
                                sources,
                                retrieval_quality,
                                grounding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s)
                            RETURNING id
                        """, (
                            data.chat_id,
                            "assistant",
                            answer,
                            json.dumps(sources, default=str),
                            json.dumps(retrieval_quality)
                            if retrieval_quality else None,
                            json.dumps(grounding)
                            if grounding else None
                        ))

                        assistant_message_id = cursor.fetchone()["id"]

                        cursor.execute("""
                            UPDATE chats
                            SET title = %s
                            WHERE chat_id = %s
                            AND title = 'New Chat'
                        """, (
                            data.question[:40],
                            data.chat_id
                        ))

                        conn.commit()

                    finally:

                        conn.close()

                    yield (
                        "data: "
                        + json.dumps({
                            "type": "done",
                            "message_id": assistant_message_id
                        })
                        + "\n\n"
                    )

        except Exception as e:

            error_message = str(e)

            if "All configured Groq models" in error_message:

                error_message = (
                    "AI request limits have been reached. "
                    "Please try again later."
                )

            yield (
                "data: "
                + json.dumps({
                    "type": "error",
                    "content": error_message
                })
                + "\n\n"
            )

    return StreamingResponse(
        stream_response(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# =====================================================
# 18. SAVE AI ANSWER FEEDBACK
# =====================================================

@app.post("/answer-feedback")
def submit_answer_feedback(data: AnswerFeedbackRequest):

    if data.feedback not in ["like", "dislike"]:

        raise HTTPException(
            status_code=400,
            detail="Feedback must be 'like' or 'dislike'."
        )

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT chat_id
            FROM chats
            WHERE chat_id = %s
        """, (data.chat_id,))

        chat = cursor.fetchone()

        if not chat:

            raise HTTPException(
                status_code=404,
                detail="Chat not found."
            )

        cursor.execute("""
            SELECT id
            FROM messages
            WHERE id = %s
            AND chat_id = %s
            AND role = 'assistant'
        """, (
            data.message_id,
            data.chat_id
        ))

        answer = cursor.fetchone()

        if not answer:

            raise HTTPException(
                status_code=404,
                detail="AI answer message not found."
            )

    finally:

        conn.close()

    try:

        save_answer_feedback(
            data.chat_id,
            data.message_id,
            data.feedback
        )

        return {
            "message": "Feedback saved successfully.",
            "chat_id": data.chat_id,
            "message_id": data.message_id,
            "feedback": data.feedback
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )