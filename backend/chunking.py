# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# --------------------------------------------------
# 2. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_into_chunks(text):

    text = text.strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        if end < len(text):

            # Prefer splitting at paragraph boundaries
            split_position = text.rfind(
                "\n",
                start,
                end
            )

            # Otherwise split at sentence boundary
            if split_position <= start:

                split_position = text.rfind(
                    ". ",
                    start,
                    end
                )

            # Otherwise split at word boundary
            if split_position <= start:

                split_position = text.rfind(
                    " ",
                    start,
                    end
                )

            if split_position > start:

                end = split_position

        chunk = text[start:end].strip()

        if chunk:

            chunks.append(chunk)

        if end >= len(text):

            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1
        )

    return chunks


# --------------------------------------------------
# 3. CHUNK PDF PAGES
# --------------------------------------------------

def chunk_text(pages):

    all_chunks = []

    for page in pages:

        page_number = page["page"]

        text = page.get(
            "text",
            ""
        ).strip()

        if not text:
            continue

        # Split content using Module boundaries
        sections = text.split("Module: ")

        for section in sections:

            if not section.strip():
                continue

            # Preserve module context
            section_text = (
                "Module: " + section.strip()
            )

            # Split large sections
            text_chunks = split_into_chunks(
                section_text
            )

            for chunk in text_chunks:

                all_chunks.append({

                    "page": page_number,

                    "text": chunk

                })

    return all_chunks