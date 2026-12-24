from backend.generation import generate_answer

question = "What is machine learning?"

context = """
Machine learning is a branch of Artificial Intelligence.
It allows computers to learn patterns from data
and make predictions without being explicitly programmed.
"""

answer = generate_answer(question, context)

print("Question:", question)
print("\nAI Answer:", answer)