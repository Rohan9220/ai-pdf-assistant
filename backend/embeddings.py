from fastembed import TextEmbedding


# --------------------------------------------------
# 1. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = None


# --------------------------------------------------
# 2. LOAD MODEL WHEN REQUIRED
# --------------------------------------------------

def get_model():

    global model

    if model is None:

        model = TextEmbedding(
            model_name=MODEL_NAME
        )

    return model


# --------------------------------------------------
# 3. GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(chunks):

    if not isinstance(chunks, list):

        raise ValueError(
            "Input must be a list of text chunks."
        )

    if not chunks:
        return []

    chunks = [
        str(chunk).strip()
        for chunk in chunks
        if chunk and str(chunk).strip()
    ]

    if not chunks:
        return []

    embedding_model = get_model()

    embeddings = list(
        embedding_model.embed(
            chunks,
            batch_size=8
        )
    )

    return embeddings


# --------------------------------------------------
# 4. TEST EMBEDDINGS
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