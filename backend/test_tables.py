import pymupdf

document = pymupdf.open("documents/notes.pdf")

for page_number, page in enumerate(document, start=1):

    print(f"\n========== PAGE {page_number} ==========")

    tables = page.find_tables()

    print("Tables found:", len(tables.tables))

    for table in tables.tables:

        extracted_data = table.extract()

        for row in extracted_data:
            print(row)

document.close()