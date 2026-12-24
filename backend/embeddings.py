from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. LOAD EMBEDDING MODEL
# --------------------------------------------------

MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


# --------------------------------------------------
# 2. GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(chunks):

    if not chunks:
        return []

    # Validate input
    if not isinstance(chunks, list):

        raise ValueError(
            "Input must be a list of text chunks."
        )

    # Remove empty text
    chunks = [
        str(chunk).strip()
        for chunk in chunks
        if chunk and str(chunk).strip()
    ]

    if not chunks:
        return []

    # Generate normalized embeddings
    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False
    )

    return embeddings


# --------------------------------------------------
# 3. TEST EMBEDDINGS
# --------------------------------------------------

if __name__ == "__main__":

    chunks = [
        "Python is a programming language.",
        "Machine learning is a branch of AI.",
        "React is a JavaScript library."
    ]

    vectors = generate_embeddings(chunks)

    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(vectors))
    print("Dimensions:", len(vectors[0]))