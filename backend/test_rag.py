from backend.chunking import chunk_text
from backend.embeddings import generate_embeddings
from backend.rag import ask_pdf_question
from backend.pdf_extraction import extract_pdf_content


# Step 1: Extract structured content from PDF
pages = extract_pdf_content("documents/notes.pdf")

print("PDF extracted successfully!")


# Step 2: Create chunks
chunks = chunk_text(pages)

print("Total chunks:", len(chunks))


# Step 3: Generate embeddings
chunk_texts = [chunk["text"] for chunk in chunks]

chunk_embeddings = generate_embeddings(chunk_texts)

print("Embeddings generated successfully!")


# Step 4: Initialize conversation history
history = []


# Step 5: Ask the first question
question = input("\nAsk a question about your PDF: ")

result = ask_pdf_question(
    question,
    chunks,
    chunk_embeddings,
    history
)

# Display first answer
print("\nAI Answer:")
print(result["answer"])

# Save first conversation
history.append({
    "role": "user",
    "content": question
})

history.append({
    "role": "assistant",
    "content": result["answer"]
})


# Step 6: Display retrieved sources
print("\nRetrieved Sources:")

for source in result["sources"]:
    print("\nPage:", source["page"])
    print("Chunk:", source["chunk"])
    print("Similarity:", round(source["score"], 4))


# Step 7: Ask a follow-up question
follow_up = input("\nAsk a follow-up question: ")

follow_up_result = ask_pdf_question(
    follow_up,
    chunks,
    chunk_embeddings,
    history
)

print("\nFollow-up Answer:")
print(follow_up_result["answer"])


# Step 8: Display follow-up sources
print("\nFollow-up Sources:")

for source in follow_up_result["sources"]:
    print("\nPage:", source["page"])
    print("Chunk:", source["chunk"])
    print("Similarity:", round(source["score"], 4))