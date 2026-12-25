
import re
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from backend.embeddings import generate_embeddings


# ==================================================
# 1. CREATE VECTOR STORE
# ==================================================

def create_vector_store(chunks):

    if not chunks:
        return np.array([])

    chunk_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    chunk_embeddings = generate_embeddings(
        chunk_texts
    )

    return np.array(chunk_embeddings)


# ==================================================
# 2. NORMALIZE TEXT
# ==================================================

def normalize_query(query):

    query = str(query).lower().strip()

    query = query.replace("\u202f", " ")
    query = query.replace("\u00a0", " ")

    query = re.sub(
        r"[^a-z0-9\s]",
        " ",
        query
    )

    query = " ".join(query.split())

    return query


# ==================================================
# 3. KEYWORD EXTRACTION
# ==================================================

def extract_keywords(text):

    normalized = normalize_query(text)

    stop_words = {
        "what", "why", "how", "when", "where",
        "who", "which", "is", "are", "was",
        "were", "the", "a", "an", "of", "to",
        "in", "on", "for", "and", "or", "with",
        "does", "do", "did", "can", "could",
        "would", "should", "explain", "describe",
        "tell", "me", "about", "purpose", "use",
        "used", "uses", "mean", "means"
    }

    words = [
        word
        for word in normalized.split()
        if word not in stop_words and len(word) > 2
    ]

    return words


# ==================================================
# 4. FILTER CHUNKS BY MODULE
# ==================================================

def filter_by_module(query, chunks):

    query_lower = normalize_query(query)

    module_names = []

    for chunk in chunks:

        text = chunk.get("text", "")

        if text.lower().startswith("module:"):

            module_name = (
                text.split("\n")[0]
                .replace("Module:", "")
                .strip()
            )

            if module_name:
                module_names.append(module_name)

    matching_modules = [
        module
        for module in module_names
        if normalize_query(module) in query_lower
    ]

    if not matching_modules:
        return list(range(len(chunks)))

    selected_module = matching_modules[0]

    filtered_indices = []

    for index, chunk in enumerate(chunks):

        text = chunk.get("text", "")

        if text.lower().startswith(
            f"module: {selected_module.lower()}"
        ):

            filtered_indices.append(index)

    return (
        filtered_indices
        if filtered_indices
        else list(range(len(chunks)))
    )


# ==================================================
# 5. KEYWORD MATCH SCORE
# ==================================================

def calculate_keyword_score(query, chunk_text):

    query_keywords = extract_keywords(query)

    chunk_normalized = normalize_query(
        chunk_text
    )

    if not query_keywords:
        return 0.0

    matched_keywords = 0

    for keyword in query_keywords:

        if keyword in chunk_normalized:

            matched_keywords += 1

    keyword_score = (
        matched_keywords / len(query_keywords)
    )

    # Exact phrase match gets a small bonus.
    normalized_query = normalize_query(query)

    if (
        normalized_query
        and normalized_query in chunk_normalized
    ):

        keyword_score = min(
            1.0,
            keyword_score + 0.25
        )

    return keyword_score


# ==================================================
# 6. SEARCH RELEVANT CHUNKS
# ==================================================

def search_chunks(
    query,
    chunks,
    chunk_embeddings,
    top_k=5,
    threshold=0.30
):

    if not chunks:
        return []

    if chunk_embeddings is None:
        return []

    chunk_embeddings = np.asarray(
        chunk_embeddings
    )

    if chunk_embeddings.size == 0:
        return []

    # Validate embedding count.
    if len(chunk_embeddings) != len(chunks):

        raise ValueError(
            "Number of chunk embeddings does not match chunks."
        )

    if top_k <= 0:
        return []

    # ==================================================
    # STEP 1: MODULE FILTERING
    # ==================================================

    filtered_indices = filter_by_module(
        query,
        chunks
    )

    filtered_chunks = [
        chunks[index]
        for index in filtered_indices
    ]

    filtered_embeddings = chunk_embeddings[
        filtered_indices
    ]

    if len(filtered_chunks) == 0:
        return []

    # ==================================================
    # STEP 2: QUERY EMBEDDING
    # ==================================================

    query_embedding = np.asarray(
        generate_embeddings([query])
    )

    if query_embedding.size == 0:
        return []

    if query_embedding.ndim != 2:

        raise ValueError(
            "Query embedding must be a 2D array."
        )

    if filtered_embeddings.ndim != 2:

        raise ValueError(
            "Chunk embeddings must be a 2D array."
        )

    if (
        query_embedding.shape[1]
        != filtered_embeddings.shape[1]
    ):

        raise ValueError(
            "Query and document embedding dimensions do not match."
        )

    # ==================================================
    # STEP 3: SEMANTIC SIMILARITY
    # ==================================================

    semantic_scores = cosine_similarity(
        query_embedding,
        filtered_embeddings
    )[0]

    # ==================================================
    # STEP 4: HYBRID RANKING
    # ==================================================

    combined_scores = []

    for index, chunk in enumerate(filtered_chunks):

        chunk_text = chunk.get(
            "text",
            ""
        )

        semantic_score = float(
            semantic_scores[index]
        )

        keyword_score = calculate_keyword_score(
            query,
            chunk_text
        )

        # Semantic search contributes 70%.
        # Keyword matching contributes 30%.
        combined_score = (
            0.70 * semantic_score
            + 0.30 * keyword_score
        )

        combined_scores.append(
            combined_score
        )

    combined_scores = np.asarray(
        combined_scores
    )

    # ==================================================
    # STEP 5: SORT RESULTS
    # ==================================================

    ranked_indices = np.argsort(
        combined_scores
    )[::-1]

    results = []

    seen_texts = set()

    # ==================================================
    # STEP 6: SELECT RELEVANT CHUNKS
    # ==================================================

    for index in ranked_indices:

        semantic_score = float(
            semantic_scores[index]
        )

        keyword_score = calculate_keyword_score(
            query,
            filtered_chunks[index].get(
                "text",
                ""
            )
        )

        combined_score = float(
            combined_scores[index]
        )

        # Keep candidates if either semantic or
        # keyword evidence suggests relevance.
        if (
            combined_score < threshold
            and semantic_score < threshold
            and keyword_score < 0.30
        ):

            continue

        chunk = filtered_chunks[index]

        chunk_text = chunk.get(
            "text",
            ""
        ).strip()

        normalized_text = normalize_query(
            chunk_text
        )

        if normalized_text in seen_texts:
            continue

        seen_texts.add(
            normalized_text
        )

        result = {

            "page": chunk.get("page"),

            "chunk": chunk_text,

            "score": combined_score,

            "semantic_score": semantic_score,

            "keyword_score": keyword_score,

            "document_id": chunk.get(
                "document_id"
            ),

            "filename": chunk.get(
                "filename",
                "Unknown"
            )

        }

        results.append(result)

        if len(results) >= top_k:
            break

    # ==================================================
    # STEP 7: DEBUG OUTPUT
    # ==================================================

    print("\n--- Hybrid RAG Retrieval ---")

    print(f"Query: {query}")

    print(f"Retrieved chunks: {len(results)}")

    for result in results:

        print(
            f"Combined: {result['score']:.4f} | "
            f"Semantic: {result['semantic_score']:.4f} | "
            f"Keyword: {result['keyword_score']:.4f} | "
            f"Document: {result['filename']} | "
            f"Page: {result['page']}"
        )

    return results


# ==================================================
# END OF RETRIEVAL MODULE
# ==================================================
