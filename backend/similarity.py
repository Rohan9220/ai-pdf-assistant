from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love programming.",
    "I enjoy coding.",
    "I like eating pizza."
]

query = "I want to learn software development."

# Generate embeddings
sentence_embeddings = model.encode(sentences)
query_embedding = model.encode([query])

# Calculate similarity
scores = cosine_similarity(
    query_embedding,
    sentence_embeddings
)

# Display results
for sentence, score in zip(sentences, scores[0]):
    print(sentence, "->", round(float(score), 4))