
import sqlite3

DATABASE_NAME = "ai_assistant.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():
    conn = sqlite3.connect(DATABASE_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# =========================================================
# INITIALIZE DATABASE
# =========================================================

def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    # -----------------------------------------------------
    # Documents table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            total_pages INTEGER,
            total_chunks INTEGER
        )
    """)

    # -----------------------------------------------------
    # Chunks table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            page INTEGER,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,

            FOREIGN KEY (document_id)
            REFERENCES documents(document_id)
            ON DELETE CASCADE
        )
    """)

    # -----------------------------------------------------
    # Chats table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            title TEXT NOT NULL,

            FOREIGN KEY (document_id)
            REFERENCES documents(document_id)
            ON DELETE CASCADE
        )
    """)

    # -----------------------------------------------------
    # Messages table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            retrieval_quality TEXT,
            grounding TEXT,

            FOREIGN KEY (chat_id)
            REFERENCES chats(chat_id)
            ON DELETE CASCADE
        )
    """)

    # -----------------------------------------------------
    # MIGRATION: Add missing message columns
    # -----------------------------------------------------

    cursor.execute("PRAGMA table_info(messages)")

    columns = [
        row["name"]
        for row in cursor.fetchall()
    ]

    if "retrieval_quality" not in columns:

        cursor.execute("""
            ALTER TABLE messages
            ADD COLUMN retrieval_quality TEXT
        """)

    if "grounding" not in columns:

        cursor.execute("""
            ALTER TABLE messages
            ADD COLUMN grounding TEXT
        """)

    # -----------------------------------------------------
    # Chat Documents table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_documents (
            chat_id TEXT NOT NULL,
            document_id TEXT NOT NULL,

            PRIMARY KEY (chat_id, document_id),

            FOREIGN KEY (chat_id)
            REFERENCES chats(chat_id)
            ON DELETE CASCADE,

            FOREIGN KEY (document_id)
            REFERENCES documents(document_id)
            ON DELETE CASCADE
        )
    """)

    # -----------------------------------------------------
    # Suggested Questions table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS suggested_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            question TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (document_id)
            REFERENCES documents(document_id)
            ON DELETE CASCADE
        )
    """)

    # -----------------------------------------------------
    # AI Answer Feedback table
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS answer_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            feedback TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (chat_id)
            REFERENCES chats(chat_id)
            ON DELETE CASCADE,

            FOREIGN KEY (message_id)
            REFERENCES messages(id)
            ON DELETE CASCADE,

            CHECK (feedback IN ('like', 'dislike')),

            UNIQUE (message_id)
        )
    """)

    # -----------------------------------------------------
    # INDEX: Faster suggested question lookup
    # -----------------------------------------------------

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_suggested_questions_document
        ON suggested_questions(document_id)
    """)

    # -----------------------------------------------------
    # MIGRATION: Existing chats into chat_documents
    # -----------------------------------------------------

    cursor.execute("""
        INSERT OR IGNORE INTO chat_documents
        (chat_id, document_id)

        SELECT chat_id, document_id
        FROM chats
    """)

    conn.commit()
    conn.close()

    print("Database initialized successfully!")


# =========================================================
# SAVE DOCUMENT
# =========================================================

def save_document(
    document_id,
    filename,
    total_pages,
    total_chunks
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO documents
        (document_id, filename, total_pages, total_chunks)

        VALUES (?, ?, ?, ?)
    """, (
        document_id,
        filename,
        total_pages,
        total_chunks
    ))

    conn.commit()
    conn.close()


# =========================================================
# GET ALL DOCUMENTS
# =========================================================

def get_all_documents():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM documents
    """)

    documents = [
        dict(row)
        for row in cursor.fetchall()
    ]

    conn.close()

    return documents


# =========================================================
# SAVE SUGGESTED QUESTIONS
# =========================================================

def save_suggested_questions(document_id, questions):

    conn = get_connection()
    cursor = conn.cursor()

    for question in questions:

        question = question.strip()

        if not question:
            continue

        cursor.execute("""
            SELECT id
            FROM suggested_questions

            WHERE document_id = ?
            AND LOWER(question) = LOWER(?)
        """, (
            document_id,
            question
        ))

        existing = cursor.fetchone()

        if existing:
            continue

        cursor.execute("""
            INSERT INTO suggested_questions
            (document_id, question)

            VALUES (?, ?)
        """, (
            document_id,
            question
        ))

    conn.commit()
    conn.close()


# =========================================================
# GET PREVIOUSLY GENERATED QUESTIONS
# =========================================================

def get_saved_suggested_questions(document_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT question
        FROM suggested_questions

        WHERE document_id = ?

        ORDER BY id ASC
    """, (document_id,))

    questions = [
        row["question"]
        for row in cursor.fetchall()
    ]

    conn.close()

    return questions


# =========================================================
# DELETE SUGGESTED QUESTIONS FOR A DOCUMENT
# =========================================================

def delete_suggested_questions(document_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM suggested_questions
        WHERE document_id = ?
    """, (document_id,))

    conn.commit()
    conn.close()


# =========================================================
# SAVE AI ANSWER FEEDBACK
# =========================================================

def save_answer_feedback(chat_id, message_id, feedback):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO answer_feedback
        (chat_id, message_id, feedback)

        VALUES (?, ?, ?)

        ON CONFLICT(message_id)

        DO UPDATE SET
            feedback = excluded.feedback,
            created_at = CURRENT_TIMESTAMP
    """, (
        chat_id,
        message_id,
        feedback
    ))

    conn.commit()
    conn.close()

    return True


# =========================================================
# RUN DATABASE INITIALIZATION
# =========================================================

if __name__ == "__main__":
    initialize_database()
