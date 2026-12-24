import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from backend.embeddings import generate_embeddings


# --------------------------------------------------
# 1. CREATE VECTOR STORE
# --------------------------------------------------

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


# --------------------------------------------------
# 2. NORMALIZE QUERY
# --------------------------------------------------

def normalize_query(query):

    query = str(query).lower().strip()

    query = query.replace("\u202f", " ")
    query = query.replace("\u00a0", " ")

    query = " ".join(query.split())

    return query


# --------------------------------------------------
# 3. FILTER CHUNKS BY MODULE
# --------------------------------------------------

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

    return filtered_indices if filtered_indices else list(range(len(chunks)))


# --------------------------------------------------
# 4. SEARCH RELEVANT CHUNKS
# --------------------------------------------------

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

    # Validate embedding count
    if len(chunk_embeddings) != len(chunks):

        raise ValueError(
            "Number of chunk embeddings does not match chunks."
        )

    # Validate top_k
    if top_k <= 0:
        return []

    # --------------------------------------------------
    # STEP 1: MODULE FILTERING
    # --------------------------------------------------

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

    # --------------------------------------------------
    # STEP 2: GENERATE QUERY EMBEDDING
    # --------------------------------------------------

    query_embedding = np.asarray(
        generate_embeddings([query])
    )

    if query_embedding.size == 0:
        return []

    # Validate dimensions
    if query_embedding.ndim != 2:

        raise ValueError(
            "Query embedding must be a 2D array."
        )

    if filtered_embeddings.ndim != 2:

        raise ValueError(
            "Chunk embeddings must be a 2D array."
        )

    if query_embedding.shape[1] != filtered_embeddings.shape[1]:

        raise ValueError(
            "Query and document embedding dimensions do not match."
        )

    # --------------------------------------------------
    # STEP 3: CALCULATE SIMILARITY
    # --------------------------------------------------

    scores = cosine_similarity(
        query_embedding,
        filtered_embeddings
    )[0]

    # --------------------------------------------------
    # STEP 4: SORT RESULTS
    # --------------------------------------------------

    ranked_indices = np.argsort(
        scores
    )[::-1]

    results = []

    seen_texts = set()

    # --------------------------------------------------
    # STEP 5: SELECT RELEVANT CHUNKS
    # --------------------------------------------------

    for index in ranked_indices:

        score = float(
            scores[index]
        )

        if score < threshold:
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

            "score": score,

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

    # --------------------------------------------------
    # STEP 6: DEBUG OUTPUT
    # --------------------------------------------------

    print("\n--- Smart RAG Retrieval ---")

    print(f"Query: {query}")

    print(f"Retrieved chunks: {len(results)}")

    for result in results:

        print(
            f"Score: {result['score']:.4f} | "
            f"Document: {result['filename']} | "
            f"Page: {result['page']}"
        )

    return results