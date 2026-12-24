from backend.pdf_extraction import extract_pdf_content

pages = extract_pdf_content("documents/notes.pdf")

for page in pages:

    print(f"\n========== PAGE {page['page']} ==========")

    print(page["text"])