import pymupdf


def extract_text_from_pdf(pdf_path):
    with pymupdf.open(pdf_path) as document:
        pages_text = [page.get_text() for page in document]

    return "\n".join(pages_text)