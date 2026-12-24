
from backend.retrieval import search_chunks
from backend.generation import (
    generate_answer,
    generate_answer_stream,
    rewrite_query,
    verify_answer_grounding
)

RETRIEVAL_TOP_K = 5

NO_INFORMATION_MESSAGE = (
    "The information is not available in the document."
)


# =====================================================
# 1. RETRIEVAL QUALITY EVALUATION
# =====================================================

def evaluate_retrieval(results):
    """
    Evaluate the relevance of retrieved document chunks.
    """

    if not results:
        return {
            "quality": "weak",
            "average_score": 0.0,
            "confidence": "low"
        }

    scores = [
        result.get("score", 0.0)
        for result in results
    ]

    average_score = sum(scores) / len(scores)

    if average_score >= 0.75:
        quality = "strong"
        confidence = "high"

    elif average_score >= 0.60:
        quality = "good"
        confidence = "high"

    elif average_score >= 0.45:
        quality = "moderate"
        confidence = "medium"

    else:
        quality = "weak"
        confidence = "low"

    return {
        "quality": quality,
        "average_score": round(average_score, 3),
        "confidence": confidence
    }


# =====================================================
# 2. AI ANSWER GROUNDING VERIFICATION
# =====================================================

def evaluate_grounding(
    question,
    answer,
    context,
    results
):
    """
    Verify whether the generated answer is supported
    by the retrieved PDF context.
    """

    if not results:
        return {
            "status": "unsupported",
            "warning": True,
            "message": (
                "No relevant document content was retrieved. "
                "The answer could not be verified against the PDF."
            ),
            "verification_method": "ai_source_check"
        }

    return verify_answer_grounding(
        question=question,
        answer=answer,
        context=context
    )


# =====================================================
# 3. FOLLOW-UP QUESTION REWRITING
# =====================================================

def prepare_question(question, history):
    """
    Rewrite follow-up questions into standalone questions.

    If rewriting fails, use the original question.
    """

    try:
        rewritten_question = rewrite_query(
            question,
            history
        )

        if (
            isinstance(rewritten_question, str)
            and rewritten_question.strip()
        ):
            return rewritten_question.strip()

    except Exception as e:
        print(f"Question rewriting failed: {e}")

    return question


# =====================================================
# 4. RETRIEVE DOCUMENT CONTEXT
# =====================================================

def retrieve_context(
    question,
    chunks,
    chunk_embeddings
):
    """
    Retrieve relevant document chunks and evaluate quality.
    """

    results = search_chunks(
        question,
        chunks,
        chunk_embeddings,
        top_k=RETRIEVAL_TOP_K
    )

    evaluation = evaluate_retrieval(results)

    print("\n========== RAG QUALITY REPORT ==========")
    print("Question:", question)
    print("Retrieved Chunks:", len(results))
    print("Average Similarity:", evaluation["average_score"])
    print("Retrieval Quality:", evaluation["quality"])
    print("Confidence Level:", evaluation["confidence"])

    for result in results:
        print(
            f"Page: {result.get('page')} | "
            f"Score: {result.get('score')}"
        )

    print("=======================================\n")

    return results, evaluation


# =====================================================
# 5. NORMAL PDF QUESTION ANSWERING
# =====================================================

def ask_pdf_question(
    question,
    chunks,
    chunk_embeddings,
    history=None
):
    """
    Non-streaming PDF question answering.
    """

    standalone_question = prepare_question(
        question,
        history
    )

    results, evaluation = retrieve_context(
        standalone_question,
        chunks,
        chunk_embeddings
    )

    if not results:

        answer = NO_INFORMATION_MESSAGE

        grounding = evaluate_grounding(
            question=standalone_question,
            answer=answer,
            context="",
            results=[]
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [],
            "retrieval_quality": evaluation,
            "grounding": grounding
        }

    context = "\n\n".join(
        result["chunk"]
        for result in results
    )

    answer = generate_answer(
        standalone_question,
        context,
        history
    )

    grounding = evaluate_grounding(
        question=standalone_question,
        answer=answer,
        context=context,
        results=results
    )

    return {
        "question": question,
        "answer": answer,
        "sources": results,
        "retrieval_quality": evaluation,
        "grounding": grounding
    }


# =====================================================
# 6. STREAMING PDF QUESTION ANSWERING
# =====================================================

def ask_pdf_question_stream(
    question,
    chunks,
    chunk_embeddings,
    history=None
):
    """
    Streaming PDF question answering.

    Events:
    quality   -> retrieval evaluation
    answer    -> generated answer text
    sources   -> retrieved PDF chunks
    grounding -> AI answer support verification
    done      -> stream completion
    """

    standalone_question = prepare_question(
        question,
        history
    )

    results, evaluation = retrieve_context(
        standalone_question,
        chunks,
        chunk_embeddings
    )

    yield {
        "type": "quality",
        "content": evaluation
    }

    if not results:

        answer = NO_INFORMATION_MESSAGE

        grounding = evaluate_grounding(
            question=standalone_question,
            answer=answer,
            context="",
            results=[]
        )

        yield {
            "type": "answer",
            "content": answer
        }

        yield {
            "type": "sources",
            "content": []
        }

        yield {
            "type": "grounding",
            "content": grounding
        }

        yield {
            "type": "done",
            "content": None
        }

        return

    context = "\n\n".join(
        result["chunk"]
        for result in results
    )

    answer_parts = []

    for piece in generate_answer_stream(
        standalone_question,
        context,
        history
    ):

        answer_parts.append(piece)

        yield {
            "type": "answer",
            "content": piece
        }

    complete_answer = "".join(answer_parts)

    # Verify completed answer against PDF context
    grounding = evaluate_grounding(
        question=standalone_question,
        answer=complete_answer,
        context=context,
        results=results
    )

    yield {
        "type": "sources",
        "content": results
    }

    yield {
        "type": "grounding",
        "content": grounding
    }

    yield {
        "type": "done",
        "content": None
    }
