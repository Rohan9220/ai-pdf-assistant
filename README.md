# AI PDF Assistant

An AI-powered PDF question-answering application built using **React, FastAPI, and Retrieval-Augmented Generation (RAG)**.

Upload PDF documents, ask questions in natural language, and receive AI-generated answers grounded in document content, with source references and answer verification.

## Application Preview

![AI PDF Assistant Screenshot](screenshots/ai-pdf-assistant.png)

## Features

- **PDF Upload and Processing** — Upload and extract content from PDF documents.
- **RAG-Based Question Answering** — Retrieve relevant document chunks before generating answers.
- **Multi-PDF Chat** — Ask questions across multiple documents.
- **Streaming Responses** — Receive answers progressively instead of waiting for the complete response.
- **Source References** — View relevant document sources and navigate to PDF pages.
- **Answer Grounding Verification** — Check whether generated answers are supported by retrieved document content.
- **PDF Summarization** — Generate document summaries and download them as PDFs.
- **Chat History Management** — Create, rename, switch, search, clear, and delete conversations.
- **Suggested Questions** — Generate AI-based questions related to uploaded documents.
- **Answer Feedback** — Provide positive or negative feedback on generated answers.
- **Chat Export** — Export conversations as PDF files.
- **Retrieval Quality Indicator** — View an indicator of retrieval relevance.
- **Error Handling** — Handle AI service errors and rate limits with user-friendly messages.

## Tech Stack

### Frontend

- React
- Vite
- JavaScript
- Axios
- React Markdown
- React PDF
- jsPDF

### Backend

- Python
- FastAPI
- Uvicorn
- SQLite
- PyMuPDF

### AI and Retrieval

- Groq API
- Sentence Transformers
- all-MiniLM-L6-v2 Embedding Model
- NumPy
- Scikit-learn
- Retrieval-Augmented Generation (RAG)

## Architecture

```text
                 User
                  |
                  v
          React Frontend
                  |
                  v
           FastAPI Backend
                  |
                  v
          PDF Text Extraction
                  |
                  v
          Text Chunking
                  |
                  v
          Embedding Generation
                  |
                  v
          Vector Retrieval
                  |
                  v
       Relevant Document Context
                  |
                  v
          Groq LLM Generation
                  |
                  v
       Grounding Verification
                  |
                  v
       Answer + Source References
                  |
                  v
          React Frontend
```

## Project Structure

```text
ai-pdf-assistant/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── database.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── generation.py
│   ├── pdf_extraction.py
│   ├── pdf_processor.py
│   ├── rag.py
│   ├── retrieval.py
│   └── similarity.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

Install the following:

- Python 3.11 or a compatible version
- Node.js and npm
- Git
- Groq API Key

### 1. Clone the Repository

```bash
git clone https://github.com/Rohan9220/ai-pdf-assistant.git
cd ai-pdf-assistant
```

### 2. Set Up the Backend

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual API key.

**Never upload your `.env` file or API key to GitHub.**

### 4. Run the Backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

Backend:

`http://localhost:8000`

API Documentation:

`http://localhost:8000/docs`

### 5. Set Up the Frontend

Open a separate terminal:

```bash
cd frontend
npm install
```

### 6. Run the Frontend

```bash
npm run dev
```

Frontend:

`http://localhost:5173`

## How It Works

1. The user uploads one or more PDF documents.
2. The backend extracts document text.
3. Extracted text is divided into manageable chunks.
4. Chunks are converted into vector embeddings.
5. When a question is submitted, relevant chunks are retrieved.
6. Retrieved context is passed to the language model.
7. The AI generates an answer using document context.
8. Answer grounding verification evaluates whether the answer is supported by the retrieved information.
9. The frontend displays the answer, sources, and verification information.

## Project Highlights

This project demonstrates practical implementation of:

- Full-stack application development
- REST API development using FastAPI
- React frontend integration
- Retrieval-Augmented Generation
- Semantic search and vector embeddings
- LLM API integration
- Streaming AI responses
- PDF processing and extraction
- SQLite database design
- Error handling and API rate-limit handling
- Source-grounded AI response generation
- Production frontend build validation
- Git and GitHub version control

## Future Improvements

- Cloud deployment
- Authentication and user-specific document storage
- Improved retrieval evaluation
- Advanced document parsing
- Performance optimization for large PDFs

## Author

**Rohan Deshmukh**

GitHub: https://github.com/Rohan9220

## License

This project is currently available for personal learning and portfolio demonstration.
