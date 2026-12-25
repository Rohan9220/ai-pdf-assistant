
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
    Normalize text for keyword and phrase comparison.
    """

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return " ".join(text.split())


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
        "show", "define", "definition", "each",
        "five", "four", "three", "two", "one",
        "types", "type", "examples", "example",
        "list", "name", "mention", "provide",
        "details", "different", "common",
        "specific", "following", "below",
        "above", "including", "contains",
        "contain", "discuss", "structure",
        "structures", "describe", "their",
        "its", "such", "many", "most"
    }

    normalized = normalize_text(question)

    return [
        word
        for word in normalized.split()
        if word not in stop_words and len(word) > 2
    ]


# =====================================================
# 3. TOPIC PHRASE EXTRACTION
# =====================================================

def extract_topic_phrases(question):
    """
    Extract the core topic from a question by removing
    question structures and requests for details.
    """

    normalized = normalize_text(question)

    removal_phrases = [
        "what are",
        "what is",
        "why are",
        "why is",
        "how do",
        "how does",
        "how can",
        "how to",
        "give an example of",
        "give examples of",
        "provide examples of",
        "explain the",
        "describe the",
        "list the",
        "name the",
        "types of",
        "type of",
        "five",
        "four",
        "three",
        "two",
        "one",
        "each",
        "examples",
        "example",
        "details",
        "different",
        "common",
        "specific",
        "following",
        "below",
        "above",
        "in detail",
        "and give",
        "and explain",
        "and describe"
    ]

    for phrase in removal_phrases:
        normalized = normalized.replace(
            phrase,
            " "
        )

    return " ".join(normalized.split())


# =====================================================
# 4. TOPIC MATCH DETECTION
# =====================================================

def detect_topic_match(question, results):
    """
    Detect whether the core topic appears in retrieved
    document chunks.

    Topic detection is independent of whether the
    requested details are present.
    """

    if not results or not question:
        return False

    context = normalize_text(
        " ".join(
            result.get("chunk", "")
            for result in results
        )
    )

    topic_phrase = extract_topic_phrases(
        question
    )

    # Direct core-topic phrase match.
    if (
        topic_phrase
        and len(topic_phrase.split()) >= 2
        and topic_phrase in context
    ):
        return True

    keywords = extract_question_keywords(
        question
    )

    if not keywords:
        return False

    # Check meaningful keyword pairs.
    for index in range(
        len(keywords) - 1
    ):

        phrase = (
            keywords[index]
            + " "
            + keywords[index + 1]
        )

        if phrase in context:
            return True

    # Match a reasonable portion of core keywords.
    matched = sum(
        1
        for keyword in keywords
        if keyword in context
    )

    return (
        matched / len(keywords)
    ) >= 0.40


# =====================================================
# 5. DETAIL PRESENCE DETECTION
# =====================================================

def detect_details_match(question, results):
    """
    Determine whether the document contains the
    requested details rather than merely mentioning
    the question's topic.

    For requests involving types or examples:
    - Topic words alone do not count.
    - Detail-specific keywords must be present.
    - The retrieved text must contain additional
      meaningful information related to the request.

    This is a heuristic, not a guaranteed semantic
    assessment of document completeness.
    """

    if not results or not question:
        return False

    context = normalize_text(
        " ".join(
            result.get("chunk", "")
            for result in results
        )
    )

    question_normalized = normalize_text(
        question
    )

    # -------------------------------------------------
    # DETECT DETAIL REQUEST TYPE
    # -------------------------------------------------

    asks_for_types = bool(
        re.search(
            r"\b(types|type|kinds|kind|categories|category)\b",
            question_normalized
        )
    )

    asks_for_examples = bool(
        re.search(
            r"\b(example|examples|illustrate)\b",
            question_normalized
        )
    )

    asks_for_explanation = bool(
        re.search(
            r"\b(explain|describe|purpose|why|how)\b",
            question_normalized
        )
    )

    # -------------------------------------------------
    # TYPES REQUEST
    # -------------------------------------------------

    if asks_for_types:

        type_evidence = [
            "types of",
            "different types",
            "categories of",
            "kinds of",
            "classification",
            "classified into",
            "following types",
            "five types",
            "four types",
            "three types",
            "two types"
        ]

        if not any(
            phrase in context
            for phrase in type_evidence
        ):

            return False

    # -------------------------------------------------
    # EXAMPLES REQUEST
    # -------------------------------------------------

    if asks_for_examples:

        example_evidence = [
            "example",
            "examples",
            "for instance",
            "such as",
            "illustration",
            "sample question",
            "sample questions"
        ]

        if not any(
            phrase in context
            for phrase in example_evidence
        ):

            return False

    # -------------------------------------------------
    # EXPLANATION REQUEST
    # -------------------------------------------------

    if asks_for_explanation:

        explanation_evidence = [
            "because",
            "in order to",
            "this means",
            "the purpose",
            "is used to",
            "helps to",
            "designed to",
            "refers to",
            "defined as",
            "works by",
            "process of"
        ]

        if not any(
            phrase in context
            for phrase in explanation_evidence
        ):

            return False

    # -------------------------------------------------
    # GENERIC DETAIL MATCH
    # -------------------------------------------------

    topic_keywords = {
        "data",
        "sufficiency",
        "reasoning",
        "deductive",
        "questions",
        "question"
    }

    question_keywords = extract_question_keywords(
        question
    )

    detail_keywords = [
        keyword
        for keyword in question_keywords
        if keyword not in topic_keywords
    ]

    if not detail_keywords:
        return False

    matched_detail_keywords = sum(
        1
        for keyword in detail_keywords
        if keyword in context
    )

    detail_ratio = (
        matched_detail_keywords
        / len(detail_keywords)
    )

    return detail_ratio >= 0.60


# =====================================================
# 6. RETRIEVAL QUALITY EVALUATION
# =====================================================

def evaluate_retrieval(results, question=None):
    """
    Evaluate retrieval quality using:
    - Average retrieval score
    - Highest retrieval score
    - Topic presence
    - Requested detail presence
    - Number of relevant chunks

    Does not modify or artificially increase scores.
    """

    if not results:

        return {
            "quality": "weak",
            "average_score": 0.0,
            "highest_score": 0.0,
            "confidence": "low",
            "topic_found": False,
            "details_found": False,
            "context_level": "none",
            "relevant_chunks": 0,
            "message": (
                "No relevant document content was retrieved."
            )
        }

    scores = [
        float(result.get("score", 0.0))
        for result in results
    ]

    average_score = sum(scores) / len(scores)

    highest_score = max(scores)

    relevant_chunks = sum(
        1
        for score in scores
        if score >= 0.45
    )

    topic_found = detect_topic_match(
        question,
        results
    ) if question else False

    details_found = detect_details_match(
        question,
        results
    ) if question else False

    # -------------------------------------------------
    # QUALITY LEVEL
    # -------------------------------------------------

    if (
        average_score >= 0.75
        and relevant_chunks >= 2
    ):

        quality = "strong"
        confidence = "high"

        context_level = (
            "detailed_context"
            if details_found
            else "topic_found"
        )

        message = (
            "Multiple highly relevant document chunks "
            "were retrieved."
        )

    elif (
        average_score >= 0.60
        or (
            highest_score >= 0.70
            and relevant_chunks >= 2
        )
    ):

        quality = "good"
        confidence = "high"

        if topic_found and not details_found:

            context_level = "topic_found"

            message = (
                "The topic appears in the document, "
                "but the requested details may be missing."
            )

        else:

            context_level = "relevant_context"

            message = (
                "Relevant document information was retrieved."
            )

    elif (
        highest_score >= 0.50
        or (
            topic_found
            and highest_score >= 0.35
        )
    ):

        quality = "moderate"
        confidence = "medium"

        if topic_found and not details_found:

            context_level = "topic_found"

            message = (
                "The topic appears in the document, "
                "but detailed supporting information "
                "answering the question is limited."
            )

        elif topic_found:

            context_level = "relevant_context"

            message = (
                "The topic appears in the document, "
                "and some supporting information was retrieved."
            )

        else:

            context_level = "partial_context"

            message = (
                "Some relevant information was retrieved, "
                "but the supporting context is limited."
            )

    else:

        quality = "weak"
        confidence = "low"

        if topic_found and not details_found:

            context_level = "topic_found"

            message = (
                "The topic is mentioned in the document, "
                "but the requested details were not found "
                "in the retrieved context."
            )

        else:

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
        "details_found": details_found,
        "context_level": context_level,
        "relevant_chunks": relevant_chunks,
        "message": message
    }


# =====================================================
# 7. AI ANSWER GROUNDING VERIFICATION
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
# 8. FOLLOW-UP QUESTION REWRITING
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
# 9. RETRIEVE DOCUMENT CONTEXT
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
        "Details Found:",
        evaluation["details_found"]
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
# 10. NORMAL PDF QUESTION ANSWERING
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
# 11. STREAMING PDF QUESTION ANSWERING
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
