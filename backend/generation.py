
# =====================================================
# AI PDF ASSISTANT — GENERATION MODULE
# Improved RAG Answer Quality
# Automatic Model Fallback + Rate Limit Handling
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

    First tries the primary model.
    If it fails, tries configured fallback models.

    Returns:
        Groq response or streaming response.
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
# 7. ANSWER PROMPT CREATION — IMPROVED RAG
# =====================================================
# =====================================================
# 7. ANSWER PROMPT CREATION — STRICT PDF GROUNDING
# =====================================================

def create_answer_prompt(question, context, history=None):

    conversation_history = format_history(history)

    # Detect questions that explicitly ask what the PDF contains.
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

    conversation_history = format_history(history)

    prompt = f"""
You are an intelligent AI PDF Assistant with strong reasoning
and document understanding abilities.

Your task is to answer the user's question accurately,
helpfully, and transparently using the retrieved PDF context.

IMPORTANT ANSWERING RULES:

1. First determine what information the PDF context actually contains.

2. If the PDF directly answers the question:
   Answer clearly using the document information.

3. If the PDF provides PARTIAL information:
   Explain the relevant information that is present.
   Clearly identify what the PDF does not explicitly explain.
   Do not reject the entire question just because the PDF
   does not contain a complete definition or explanation.

4. If the PDF mentions a topic but does not explain it:
   First explain what the PDF says about that topic.
   Then, if useful, provide a general conceptual explanation
   using your own knowledge.
   Clearly label this additional explanation as:
   "General explanation (not explicitly stated in the PDF):"

5. If the question asks for a definition, purpose, meaning,
   example, application, or conceptual explanation of a topic
   mentioned in the PDF:
   You may provide a helpful general explanation even if
   the PDF only lists the topic.
   Clearly distinguish this from document content.

6. If the PDF provides some relevant information but not
   enough to answer every part:
   Answer the supported parts.
   Explain which specific details are missing.
   Do not say that the entire answer is unavailable.

7. If the retrieved context is completely unrelated to the
   question and contains no useful information:
   State that the retrieved PDF context does not contain
   the requested information.
   You may offer a clearly labeled general explanation
   if it would help answer the question.

8. Never falsely claim that general knowledge is directly
   stated in the PDF.

9. Never invent document-specific facts, quotations,
   statistics, page contents, or definitions.

10. Use conversation history only to understand the question
    and follow-up references.
    Do not treat previous AI answers as verified PDF facts.

11. Use simple, clear, educational language.

12. Answer the actual question directly.
    Avoid unnecessary introductions and repetitive disclaimers.

13. Use bullet points, examples, or headings when they
    improve readability.

14. If the user asks a conceptual question, prefer a useful
    explanation over a short refusal.

15. If the PDF contains only a topic outline, explain that
    it is an outline and supplement with clearly labeled
    general knowledge where appropriate.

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
            "The AI returned an empty summary."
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
# =====================================================

def verify_answer_grounding(
    question,
    answer,
    context
):

    prompt = f"""
You are an AI answer-grounding verification system.

Compare the generated answer against the retrieved PDF context.

The answer may contain a clearly labeled general explanation.
Do not treat all general knowledge as a document-supported fact.

QUESTION:

{question}

PDF CONTEXT:

{context}

GENERATED ANSWER:

{answer}

RULES:

1. Use only the provided PDF context to determine
   whether document-specific claims are supported.

2. Do not use outside knowledge to justify claims
   as being present in the PDF.

3. Identify unsupported or contradicted claims.

4. Do not mark accurate paraphrases as unsupported.

5. If all document-specific claims are supported,
   use likely_supported.

6. If the answer makes unsupported claims about the PDF,
   use unsupported.

7. If verification is unclear,
   use needs_review.

8. A clearly labeled general explanation that is not
   claimed to come from the PDF should not automatically
   make the answer unsupported.

9. Provide a short explanation.

10. List unsupported claims and reasons.

11. Suggest corrections using only PDF information.

12. Return ONLY valid JSON.

13. Do not include markdown fences.

JSON FORMAT:

{{
    "status": "likely_supported",
    "message": "The document-specific claims appear supported by the context.",
    "unsupported_claims": [],
    "corrections": []
}}

VALID STATUSES:

likely_supported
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

        return {
            "status": status,
            "warning": status != "likely_supported",
            "message": message,
            "unsupported_claims": valid_claims,
            "corrections": valid_corrections,
            "verification_method": "ai_verifier"
        }

    except Exception as e:

        print(
            f"Grounding verification failed: {e}"
        )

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
