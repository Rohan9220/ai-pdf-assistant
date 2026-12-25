
import os
from dotenv import load_dotenv
from supabase import create_client


# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(BASE_DIR, ".env"))


# =========================================================
# SUPABASE CONFIGURATION
# =========================================================

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

BUCKET_NAME = "pdf-documents"


if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError(
        "Supabase environment variables are missing. "
        "Please check your project .env file."
    )


# =========================================================
# SUPABASE CLIENT
# =========================================================

supabase = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)


# =========================================================
# UPLOAD PDF TO SUPABASE STORAGE
# =========================================================

def upload_pdf_to_storage(file_path, document_id):
    """
    Upload a PDF to Supabase Storage.
    Returns the storage path.
    """

    storage_path = f"{document_id}.pdf"

    with open(file_path, "rb") as pdf_file:
        pdf_data = pdf_file.read()

    supabase.storage.from_(BUCKET_NAME).upload(
        path=storage_path,
        file=pdf_data,
        file_options={
            "content-type": "application/pdf"
        }
    )

    return storage_path


# =========================================================
# DOWNLOAD PDF FROM SUPABASE STORAGE
# =========================================================

def download_pdf_from_storage(storage_path):
    """
    Download a PDF from Supabase Storage.
    Returns PDF bytes.
    """

    return supabase.storage.from_(BUCKET_NAME).download(
        storage_path
    )


# =========================================================
# DELETE PDF FROM SUPABASE STORAGE
# =========================================================

def delete_pdf_from_storage(storage_path):
    """
    Delete a PDF from Supabase Storage.
    """

    supabase.storage.from_(BUCKET_NAME).remove(
        [storage_path]
    )

    return True
