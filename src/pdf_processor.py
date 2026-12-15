
import pymupdf


def extract_pdf_content(pdf_bytes):

    try:
        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as pdf:

            pages = []

            for page_number, page in enumerate(pdf, start=1):

                page_text = page.get_text("text")

                pages.append({
                    "page_number": page_number,
                    "text": page_text.strip()
                })

            full_text = "\n\n".join(
                f"--- Page {page['page_number']} ---\n{page['text']}"
                for page in pages
                if page["text"]
            )

            return {
                "success": True,
                "total_pages": len(pdf),
                "pages": pages,
                "full_text": full_text,
                "error": None
            }

    except Exception as error:

        return {
            "success": False,
            "total_pages": 0,
            "pages": [],
            "full_text": "",
            "error": str(error)
        }
