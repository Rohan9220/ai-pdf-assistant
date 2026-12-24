
import pymupdf


def clean_cell(value):
    """
    Convert extracted table cells into clean text.
    """

    if value is None:
        return ""

    return str(value).strip()


def extract_pdf_content(pdf_path):
    """
    Extract structured content from tables and normal text
    from a PDF while preserving original page numbers.
    """

    pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            page_content = []

            try:
                tables = page.find_tables()

                if tables.tables:

                    for table in tables.tables:

                        rows = table.extract()

                        current_module = None

                        for row in rows:

                            if not row:
                                continue

                            row = [
                                clean_cell(cell)
                                for cell in row
                            ]

                            # Skip completely empty rows
                            if not any(row):
                                continue

                            # Skip table headings
                            if row[0].lower() == "module":
                                continue

                            # Handle notes separately
                            if (
                                len(row) > 1
                                and row[1]
                                and "Note:" in row[1]
                            ):
                                page_content.append(row[1])
                                continue

                            # Update module when a new module is found
                            if row[0]:
                                current_module = row[0]

                            topic = row[1] if len(row) > 1 else ""

                            coverage_sections = []

                            for index, cell in enumerate(
                                row[2:],
                                start=1
                            ):

                                if cell:

                                    coverage_sections.append(
                                        f"Coverage Section {index}:\n"
                                        f"{cell}"
                                    )

                            coverage_text = "\n".join(
                                coverage_sections
                            )

                            if current_module and topic:

                                structured_text = (
                                    f"Module: {current_module}\n"
                                    f"Topic: {topic}\n"
                                    f"{coverage_text}"
                                )

                                page_content.append(
                                    structured_text
                                )

                # Fallback when tables are missing
                # or produce no usable text
                if not page_content:

                    normal_text = page.get_text().strip()

                    if normal_text:
                        page_content.append(normal_text)

            except Exception as e:

                print(
                    f"PDF extraction warning on page "
                    f"{page_number}: {e}"
                )

                # Attempt normal text extraction if
                # table extraction fails
                try:

                    normal_text = page.get_text().strip()

                    if normal_text:
                        page_content = [normal_text]

                except Exception as text_error:

                    print(
                        f"Text extraction failed on page "
                        f"{page_number}: {text_error}"
                    )

            pages.append({
                "page": page_number,
                "text": "\n\n".join(page_content)
            })

    return pages
