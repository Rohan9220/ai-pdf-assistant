from backend.retrieval import search_chunks
from backend.generation import (
    generate_answer,
    generate_answer_stream,
    rewrite_query,
    verify_answer_grounding
)

import re


# =====================================================
# CONFIGURATION
# =====================================================

RETRIEVAL_TOP_K = 5

NO_INFORMATION_MESSAGE = (
    "The information is not available in the document."
)


# =====================================================
# 1. TEXT NORMALIZATION
# =====================================================

def normalize_text(text):
    """
    Normalize text for keyword comparison.
    """

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = " ".join(text.split())

    return text


# =====================================================
# 2. QUESTION KEYWORD EXTRACTION
# =====================================================

def extract_question_keywords(question):
    """
    Extract meaningful keywords from the question.
    """

    stop_words = {
        "what", "why", "how", "when", "where",
        "who", "which", "is", "are", "was",
        "were", "the", "a", "an", "of", "to",
        "in", "on", "for", "and", "or", "with",
        "does", "do", "did", "can", "could",
        "would", "should", "explain", "describe",
        "tell", "me", "about", "purpose", "use",
        "used", "uses", "mean", "means", "give",
        "show", "define", "definition"
    }

    normalized = normalize_text(question)

    keywords = [
        word
        for word in normalized.split()
        if word not in stop_words and len(word) > 2
    ]

    return keywords


# =====================================================
# 3. TOPIC MATCH DETECTION
# =====================================================

def detect_topic_match(question, results):
    """
    Detect whether the question topic appears
    explicitly in retrieved document chunks.
    """

    if not results or not question:
        return False

    question_keywords = extract_question_keywords(
        question
    )

    if not question_keywords:
        return False

    combined_context = " ".join(
        result.get("chunk", "")
        for result in results
    )

    normalized_context = normalize_text(
        combined_context
    )

    matched_keywords = sum(
        1
        for keyword in question_keywords
        if keyword in normalized_context
    )

    match_ratio = (
        matched_keywords / len(question_keywords)
    )

    return match_ratio >= 0.50


# =====================================================
# 4. RETRIEVAL QUALITY EVALUATION
# =====================================================

def evaluate_retrieval(results, question=None):
    """
    Improved retrieval evaluation.

    Considers:
    - Average retrieval score
    - Highest retrieval score
    - Explicit topic match
    - Number of relevant chunks

    Does not artificially increase similarity scores.

    Important:
    Topic presence alone does not mean that the
    document contains detailed supporting information.
    """

    if not results:

        return {
            "quality": "weak",
            "average_score": 0.0,
            "highest_score": 0.0,
            "confidence": "low",
            "topic_found": False,
            "context_level": "none",
            "message": (
                "No relevant document content was retrieved."
            )
        }

    # -------------------------------------------------
    # RETRIEVAL SCORES
    # -------------------------------------------------

    scores = [
        float(result.get("score", 0.0))
        for result in results
    ]

    average_score = sum(scores) / len(scores)

    highest_score = max(scores)

    relevant_chunks = sum(
        1 for score in scores
        if score >= 0.45
    )

    topic_found = detect_topic_match(
        question,
        results
    ) if question else False

    # -------------------------------------------------
    # QUALITY EVALUATION
    # -------------------------------------------------

    # Strong:
    # Multiple chunks have high relevance.

    if (
        average_score >= 0.75
        and relevant_chunks >= 2
    ):

        quality = "strong"
        confidence = "high"

        context_level = "detailed_context"

        message = (
            "Multiple highly relevant document chunks "
            "were retrieved."
        )

    # Good:
    # Average score is good, or the top chunk
    # is highly relevant and another chunk supports it.

    elif (
        average_score >= 0.60
        or (
            highest_score >= 0.70
            and relevant_chunks >= 2
        )
    ):

        quality = "good"
        confidence = "high"

        context_level = "relevant_context"

        message = (
            "Relevant document information was retrieved."
        )

    # Moderate:
    # The top chunk is relevant, but overall context
    # may be limited.

    elif (
        highest_score >= 0.50
        or (
            topic_found
            and highest_score >= 0.35
        )
    ):

        quality = "moderate"
        confidence = "medium"

        if topic_found:

            context_level = "topic_found"

            message = (
                "The topic appears in the document, "
                "but detailed supporting information "
                "may be limited."
            )

        else:

            context_level = "partial_context"

            message = (
                "Some relevant information was retrieved, "
                "but the supporting context is limited."
            )

    # Weak:
    # Neither the top chunk nor overall context
    # provides enough evidence.

    else:

        quality = "weak"
        confidence = "low"

        context_level = "limited_context"

        message = (
            "The retrieved content has a weak match "
            "with the question. Verify the answer carefully."
        )

    # -------------------------------------------------
    # FINAL EVALUATION
    # -------------------------------------------------

    return {
        "quality": quality,
        "average_score": round(
            average_score,
            3
        ),
        "highest_score": round(
            highest_score,
            3
        ),
        "confidence": confidence,
        "topic_found": topic_found,
        "context_level": context_level,
        "relevant_chunks": relevant_chunks,
        "message": message
    }


# =====================================================
# 5. AI ANSWER GROUNDING VERIFICATION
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
# 6. FOLLOW-UP QUESTION REWRITING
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

        print(
            f"Question rewriting failed: {e}"
        )

    return question


# =====================================================
# 7. RETRIEVE DOCUMENT CONTEXT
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

    evaluation = evaluate_retrieval(
        results,
        question
    )

    print("\n========== RAG QUALITY REPORT ==========")

    print("Question:", question)

    print("Retrieved Chunks:", len(results))

    print(
        "Average Similarity:",
        evaluation["average_score"]
    )

    print(
        "Highest Similarity:",
        evaluation["highest_score"]
    )

    print(
        "Relevant Chunks:",
        evaluation["relevant_chunks"]
    )

    print(
        "Retrieval Quality:",
        evaluation["quality"]
    )

    print(
        "Confidence Level:",
        evaluation["confidence"]
    )

    print(
        "Topic Found:",
        evaluation["topic_found"]
    )

    print(
        "Context Level:",
        evaluation["context_level"]
    )

    print(
        "Evaluation:",
        evaluation["message"]
    )

    for result in results:

        print(
            f"Page: {result.get('page')} | "
            f"Score: {result.get('score')}"
        )

    print("=======================================\n")

    return results, evaluation


# =====================================================
# 8. NORMAL PDF QUESTION ANSWERING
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
# 9. STREAMING PDF QUESTION ANSWERING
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
    grounding -> answer support verification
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

    complete_answer = "".join(
        answer_parts
    )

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


# =====================================================
# END OF RAG MODULE
# =====================================================