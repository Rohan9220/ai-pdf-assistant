# =====================================================
# AI PDF ASSISTANT — GENERATION MODULE
# Improved RAG Answer Quality
# Automatic Model Fallback + Rate Limit Handling
# Strict PDF Grounding + Mixed Source Verification
# =====================================================

import os
import re
import json
from pathlib import Path
from difflib import SequenceMatcher

from dotenv import load_dotenv
from groq import Groq, RateLimitError


# =====================================================
# 1. ENVIRONMENT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing from your .env file."
    )


# =====================================================
# 2. GROQ CLIENT
# =====================================================

client = Groq(
    api_key=GROQ_API_KEY,
    max_retries=0
)


# =====================================================
# 3. MODEL CONFIGURATION
# =====================================================

PRIMARY_MODEL = "openai/gpt-oss-20b"

FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b"
]

ALL_MODELS = [
    PRIMARY_MODEL,
    *FALLBACK_MODELS
]


# =====================================================
# 4. FRIENDLY RATE LIMIT ERROR
# =====================================================

RATE_LIMIT_MESSAGE = (
    "All configured Groq models are currently unavailable "
    "because of rate limits or model access restrictions. "
    "Please check your Groq Console limits and try again later."
)


# =====================================================
# 5. UNIVERSAL GROQ REQUEST HANDLER
# =====================================================

def groq_request(
    messages,
    temperature=0.2,
    max_completion_tokens=3000,
    stream=False
):
    """
    Send a Groq request.

    Tries the primary model first.
    If it fails because of rate limits or model availability,
    tries the configured fallback models.
    """

    last_error = None

    for model in ALL_MODELS:

        try:

            print(f"Trying Groq model: {model}")

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                stream=stream
            )

            print(f"Successfully using model: {model}")

            return response

        except RateLimitError as e:

            last_error = e

            print(
                f"Rate limit reached for model {model}. "
                "Trying next model..."
            )

            continue

        except Exception as e:

            last_error = e

            error_text = str(e).lower()

            if (
                "model_not_found" in error_text
                or "model is not available" in error_text
                or "model_decommissioned" in error_text
                or "model_not_available" in error_text
            ):

                print(
                    f"Model {model} is unavailable. "
                    "Trying next model..."
                )

                continue

            raise RuntimeError(
                f"Groq API request failed: {e}"
            ) from e

    print(f"All models failed: {last_error}")

    raise RuntimeError(RATE_LIMIT_MESSAGE)


# =====================================================
# 6. CONVERSATION HISTORY FORMATTER
# =====================================================

def format_history(history=None):

    if not history:
        return ""

    formatted_history = []

    for message in history:

        if not isinstance(message, dict):
            continue

        role = message.get("role", "")
        content = message.get("content", "")

        if role not in ["user", "assistant"]:
            continue

        if not content:
            continue

        formatted_history.append(
            f"{role.upper()}: {content}"
        )

    return "\n".join(formatted_history)


# =====================================================
# 7. ANSWER PROMPT CREATION
# STRICT PDF GROUNDING + NORMAL EDUCATIONAL MODE
# =====================================================

def create_answer_prompt(question, context, history=None):

    conversation_history = format_history(history)

    strict_pdf_patterns = [
        r"\bmentioned\s+in\s+(the\s+)?(pdf|document)\b",
        r"\blisted\s+in\s+(the\s+)?(pdf|document)\b",
        r"\bstated\s+in\s+(the\s+)?(pdf|document)\b",
        r"\bprovided\s+in\s+(the\s+)?(pdf|document)\b",
        r"\bdescribed\s+in\s+(the\s+)?(pdf|document)\b",
        r"\baccording\s+to\s+(the\s+)?(pdf|document)\b",
        r"\bwhat\s+does\s+the\s+(pdf|document)\s+say\b",
        r"\bwhat\s+are\s+the\s+.*\b(in|from)\s+(the\s+)?(pdf|document)\b",
        r"\bfrom\s+the\s+(pdf|document)\b"
    ]

    strict_pdf_mode = any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in strict_pdf_patterns
    )

    if strict_pdf_mode:

        answering_mode = """
STRICT PDF-ONLY MODE:

The user explicitly asks about information contained
in the PDF.

Follow these rules:

1. Answer ONLY using information explicitly supported
   by the retrieved PDF context.

2. Do not add general knowledge, external explanations,
   examples, classifications, or assumptions.

3. If the user asks for five types but the context
   does not list five types, clearly state that the
   PDF does not provide those five types.

4. Never invent missing information to satisfy
   a requested number of points.

5. If the PDF mentions a topic but does not explain it,
   state exactly that.

6. If only partial information is available,
   provide the supported information and identify
   what is missing.

7. Do not use previous AI-generated answers as
   evidence of PDF content.

8. Keep the answer concise and directly relevant.

9. Do not provide a general explanation unless
   the user explicitly requests one.

10. Never claim that information is present in the
    PDF unless the retrieved context supports it.
"""

    else:

        answering_mode = """
NORMAL EDUCATIONAL MODE:

The user is asking a general or conceptual question.

Follow these rules:

1. First identify what information is available
   in the retrieved PDF context.

2. If the PDF directly answers the question,
   answer using the document information.

3. If the PDF provides partial information,
   explain what is available and identify
   the missing details.

4. If the PDF mentions a topic but does not explain it,
   provide the document-specific information first.

5. You may then provide a useful general explanation
   using your own knowledge.

6. Clearly label additional information as:

   "General explanation (not explicitly stated in the PDF):"

7. Never present general knowledge as a PDF fact.

8. If the retrieved context is unrelated,
   explain that the requested information was not
   found in the retrieved PDF context.

9. Use simple, clear, educational language.

10. Answer the actual question directly.

11. Use examples and bullet points when helpful.

12. Never use previous AI-generated answers as
    verified PDF evidence.
"""

    prompt = f"""
You are an intelligent AI PDF Assistant.

Your responsibility is to provide accurate,
transparent, and helpful answers using retrieved
PDF information and clearly separated general knowledge
when appropriate.

ANSWERING MODE:

{answering_mode}

IMPORTANT SOURCE RULES:

1. The retrieved PDF context is the evidence
   for document-specific claims.

2. Do not assume that a topic is explained merely
   because its name appears in the PDF.

3. Distinguish between:
   - Topic mentioned
   - Topic partially explained
   - Topic fully explained

4. Never fabricate document content.

5. Conversation history may help resolve follow-up
   questions but is not a source of verified facts.

CONVERSATION HISTORY:

{conversation_history}

RETRIEVED PDF CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    return prompt


# =====================================================
# 8. NORMAL ANSWER GENERATION
# =====================================================

def generate_answer(question, context, history=None):

    prompt = create_answer_prompt(
        question,
        context,
        history
    )

    response = groq_request(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=3000
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError(
            "The AI returned an empty answer."
        )

    return answer.strip()


# =====================================================
# 9. STREAMING ANSWER GENERATION
# =====================================================

def generate_answer_stream(question, context, history=None):

    prompt = create_answer_prompt(
        question,
        context,
        history
    )

    stream = groq_request(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=3000,
        stream=True
    )

    for chunk in stream:

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if delta and delta.content:
            yield delta.content


# =====================================================
# 10. QUERY REWRITING
# =====================================================

def rewrite_query(question, history=None):

    conversation_history = format_history(history)

    prompt = f"""
You are a search query rewriting assistant.

Rewrite the user's question into a clear standalone
search query to retrieve relevant information from a PDF.

RULES:

1. Preserve the original meaning.
2. Resolve references using conversation history.
3. Do not answer the question.
4. Do not add unrelated details.
5. Return only the rewritten question.
6. If already clear, return a cleaner version.

CONVERSATION HISTORY:

{conversation_history}

USER QUESTION:

{question}

REWRITTEN QUERY:
"""

    try:

        response = groq_request(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=300
        )

        result = response.choices[0].message.content

        return result.strip() if result else question

    except Exception as e:

        print(f"Query rewriting failed: {e}")

        return question


# =====================================================
# 11. PDF SUMMARY GENERATION
# =====================================================

def generate_pdf_summary(context):

    prompt = f"""
You are an AI PDF Assistant.

Create a clear summary of the PDF content below.

REQUIREMENTS:

1. Start with a short overview.
2. Identify main topics.
3. Explain important concepts when the PDF provides explanations.
4. Include key points and facts.
5. Use headings and bullet points.
6. Keep it easy to understand.
7. Do not invent document-specific information.
8. Use only the provided PDF content for document facts.
9. Include important definitions when available.
10. Avoid unnecessary repetition.

PDF CONTENT:

{context}

SUMMARY:
"""

    response = groq_request(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=4000
    )

    summary = response.choices[0].message.content

    if not summary:
        raise RuntimeError(
            "The AI returned an empty answer."
        )

    return summary.strip()


# =====================================================
# 12. QUESTION NORMALIZATION
# =====================================================

def normalize_question(question):

    if not question:
        return ""

    question = question.lower().strip()

    question = re.sub(
        r"[^a-z0-9\s]",
        "",
        question
    )

    question = re.sub(
        r"\s+",
        " ",
        question
    )

    return question


# =====================================================
# 13. DUPLICATE QUESTION DETECTION
# =====================================================

def is_duplicate_question(
    new_question,
    existing_questions,
    threshold=0.70
):

    normalized_new = normalize_question(new_question)

    if not normalized_new:
        return True

    for existing_question in existing_questions:

        normalized_existing = normalize_question(
            existing_question
        )

        if not normalized_existing:
            continue

        similarity = SequenceMatcher(
            None,
            normalized_new,
            normalized_existing
        ).ratio()

        if similarity >= threshold:
            return True

    return False


# =====================================================
# 14. SUGGESTED QUESTIONS GENERATION
# =====================================================

def generate_suggested_questions(
    context,
    existing_questions=None,
    target_questions=5
):

    if existing_questions is None:
        existing_questions = []

    suggested_questions = []

    max_attempts = 3

    for attempt in range(max_attempts):

        remaining = (
            target_questions - len(suggested_questions)
        )

        if remaining <= 0:
            break

        prompt = f"""
You are an intelligent AI PDF Assistant.

Generate {remaining} useful questions based only
on the PDF content.

RULES:

1. Questions must be answerable from the PDF.
2. Cover different topics.
3. Avoid duplicate questions.
4. Include conceptual and definition questions.
5. Include explanation and detail questions.
6. Keep questions concise.
7. Do not invent topics.
8. Return only a JSON array of strings.
9. Do not include markdown or explanations.

PDF CONTENT:

{context}

QUESTIONS TO AVOID:

{json.dumps(existing_questions + suggested_questions)}

GENERATED QUESTIONS:
"""

        try:

            response = groq_request(
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.5,
                max_completion_tokens=1000
            )

            content = response.choices[0].message.content

            if not content:
                continue

            content = content.strip()

            content = re.sub(
                r"^```(?:json)?",
                "",
                content
            )

            content = re.sub(
                r"```$",
                "",
                content
            )

            questions = json.loads(content.strip())

            if not isinstance(questions, list):
                continue

            for question in questions:

                if not isinstance(question, str):
                    continue

                question = question.strip()

                if not question:
                    continue

                all_existing = (
                    existing_questions + suggested_questions
                )

                if is_duplicate_question(
                    question,
                    all_existing
                ):
                    continue

                suggested_questions.append(question)

                if len(suggested_questions) >= target_questions:
                    break

        except Exception as e:

            print(
                f"Suggested question generation failed: {e}"
            )

    return suggested_questions[:target_questions]


# =====================================================
# 15. ANSWER GROUNDING VERIFICATION
# PDF CLAIMS vs GENERAL KNOWLEDGE
# DETERMINISTIC MIXED-SOURCE DETECTION
# =====================================================

def verify_answer_grounding(
    question,
    answer,
    context
):
    """
    Verify answer grounding.

    Statuses:
    - likely_supported
    - mixed_sources
    - unsupported
    - needs_review

    Uses AI verification and deterministic rules
    to improve mixed-source classification.
    """

    if not isinstance(answer, str) or not answer.strip():

        return {
            "status": "needs_review",
            "warning": True,
            "message": "The answer is empty and cannot be verified.",
            "unsupported_claims": [],
            "corrections": [],
            "verification_method": "fallback"
        }

    answer_text = answer.strip()
    answer_lower = answer_text.lower()

    has_pdf_context = (
        isinstance(context, str)
        and bool(context.strip())
    )

    # -------------------------------------------------
    # 1. DETECT CLEARLY LABELED GENERAL KNOWLEDGE
    # -------------------------------------------------

    general_knowledge_patterns = [
        r"general explanation\s*\(\s*not explicitly stated in the pdf\s*\)",
        r"general explanation\s*\(\s*not explicitly stated in the document\s*\)",
        r"general explanation\s*\(\s*not stated in the pdf\s*\)",
        r"general knowledge",
        r"outside the pdf",
        r"beyond the pdf"
    ]

    has_general_knowledge = any(
        re.search(
            pattern,
            answer_lower,
            re.IGNORECASE
        )
        for pattern in general_knowledge_patterns
    )

    # -------------------------------------------------
    # 2. DETECT DOCUMENT LIMITATION STATEMENTS
    # -------------------------------------------------

    document_limitation_patterns = [
        r"the pdf does not provide",
        r"the pdf does not explain",
        r"the pdf does not mention",
        r"the pdf does not list",
        r"the document does not provide",
        r"the document does not explain",
        r"the document does not mention",
        r"not explicitly stated in the pdf",
        r"not explicitly mentioned in the pdf",
        r"not provided in the pdf",
        r"not covered in the pdf",
        r"not included in the pdf"
    ]

    has_document_limitation = any(
        re.search(
            pattern,
            answer_lower,
            re.IGNORECASE
        )
        for pattern in document_limitation_patterns
    )

    # -------------------------------------------------
    # 3. AI VERIFIER PROMPT
    # -------------------------------------------------

    prompt = f"""
You are an AI answer-grounding verification system.

Evaluate whether the answer accurately distinguishes
PDF-supported information from general knowledge.

QUESTION:

{question}

PDF CONTEXT:

{context}

GENERATED ANSWER:

{answer}

VERIFICATION RULES:

1. Evaluate PDF-specific claims only against the
   supplied PDF context.

2. Do not assume that a topic is explained merely
   because its name appears in the PDF.

3. A claim that the PDF does not provide a detail
   may be supported if the supplied context reasonably
   establishes that the detail is absent.

4. General knowledge is not automatically unsupported
   if it is clearly labeled and not presented as PDF fact.

5. If the answer contains supported PDF information
   and clearly labeled general knowledge, use
   "mixed_sources".

6. If all substantive claims are supported by the PDF
   and no external explanation is included, use
   "likely_supported".

7. If external information is falsely presented
   as PDF content, use "unsupported".

8. If support cannot be established, use
   "needs_review".

9. Do not mark accurate paraphrases as unsupported.

10. Return only valid JSON.

JSON FORMAT:

{{
    "status": "needs_review",
    "message": "Short verification explanation.",
    "unsupported_claims": [],
    "corrections": []
}}

VALID STATUSES:

likely_supported
mixed_sources
unsupported
needs_review
"""

    try:

        response = groq_request(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=1500
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "Grounding verifier returned empty content."
            )

        content = content.strip()

        content = re.sub(
            r"^```(?:json)?",
            "",
            content
        )

        content = re.sub(
            r"```$",
            "",
            content
        )

        result = json.loads(content.strip())

        status = result.get(
            "status",
            "needs_review"
        )

        valid_statuses = [
            "likely_supported",
            "mixed_sources",
            "unsupported",
            "needs_review"
        ]

        if status not in valid_statuses:
            status = "needs_review"

        message = result.get(
            "message",
            "Grounding verification completed."
        )

        if not isinstance(message, str):
            message = "Grounding verification completed."

        unsupported_claims = result.get(
            "unsupported_claims",
            []
        )

        corrections = result.get(
            "corrections",
            []
        )

        if not isinstance(unsupported_claims, list):
            unsupported_claims = []

        if not isinstance(corrections, list):
            corrections = []

        valid_claims = []

        for item in unsupported_claims:

            if not isinstance(item, dict):
                continue

            claim = item.get("claim", "")
            reason = item.get("reason", "")

            if not isinstance(claim, str):
                continue

            if not isinstance(reason, str):
                reason = ""

            if claim.strip():

                valid_claims.append(
                    {
                        "claim": claim.strip(),
                        "reason": reason.strip()
                    }
                )

        valid_corrections = []

        for item in corrections:

            if not isinstance(item, dict):
                continue

            claim = item.get("claim", "")
            correction = item.get("correction", "")

            if not isinstance(claim, str):
                continue

            if not isinstance(correction, str):
                continue

            if claim.strip() and correction.strip():

                valid_corrections.append(
                    {
                        "claim": claim.strip(),
                        "correction": correction.strip()
                    }
                )

        # ---------------------------------------------
        # 4. DETERMINISTIC MIXED-SOURCE CORRECTION
        # ---------------------------------------------

        if (
            has_pdf_context
            and has_general_knowledge
            and status == "unsupported"
            and not valid_claims
        ):

            status = "mixed_sources"

            message = (
                "The answer includes PDF-related information "
                "and clearly labeled general knowledge. "
                "No unsupported claims were identified "
                "by the verifier."
            )

        # ---------------------------------------------
        # 5. DETECT MIXED SOURCES FROM VERIFIED STATUS
        # ---------------------------------------------

        if (
            has_pdf_context
            and has_general_knowledge
            and status == "likely_supported"
        ):

            status = "mixed_sources"

            message = (
                "The answer contains PDF-related information "
                "and clearly labeled general knowledge."
            )

        # ---------------------------------------------
        # 6. RETURN VERIFIED RESULT
        # ---------------------------------------------

        return {
            "status": status,
            "warning": status in [
                "unsupported",
                "needs_review"
            ],
            "message": message,
            "unsupported_claims": valid_claims,
            "corrections": valid_corrections,
            "verification_method": "ai_verifier_with_rules"
        }

    except Exception as e:

        print(
            f"Grounding verification failed: {e}"
        )

        # ---------------------------------------------
        # 7. SAFE FALLBACK
        # ---------------------------------------------

        if (
            has_pdf_context
            and has_general_knowledge
        ):

            return {
                "status": "mixed_sources",
                "warning": False,
                "message": (
                    "The answer combines PDF-related information "
                    "with clearly labeled general knowledge. "
                    "Automatic claim verification was unavailable."
                ),
                "unsupported_claims": [],
                "corrections": [],
                "verification_method": "deterministic_fallback"
            }

        return {
            "status": "needs_review",
            "warning": True,
            "message": (
                "The answer could not be fully verified "
                "against the retrieved document context."
            ),
            "unsupported_claims": [],
            "corrections": [],
            "verification_method": "fallback"
        }


# =====================================================
# END OF GENERATION MODULE
# =====================================================