
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "all-MiniLM-L6-v2"

model = None


# --------------------------------------------------
# 2. LOAD MODEL WHEN REQUIRED
# --------------------------------------------------

def get_model():

    global model

    if model is None:

        model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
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

    embeddings = embedding_model.encode(
        chunks,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False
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
