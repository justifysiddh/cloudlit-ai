
import pymupdf

from src.pdf_processor import extract_pdf_content


def create_sample_pdf():

    pdf = pymupdf.open()

    page = pdf.new_page()

    page.insert_text(
        (50, 50),
        "CloudLit AI Research Paper Test"
    )

    pdf_bytes = pdf.tobytes()

    pdf.close()

    return pdf_bytes


def test_pdf_text_extraction():

    pdf_bytes = create_sample_pdf()

    result = extract_pdf_content(pdf_bytes)

    assert result["success"] is True

    assert result["total_pages"] == 1

    assert "CloudLit AI Research Paper Test" in result["full_text"]


def test_pdf_page_metadata():

    pdf_bytes = create_sample_pdf()

    result = extract_pdf_content(pdf_bytes)

    assert result["pages"][0]["page_number"] == 1

    assert result["pages"][0]["text"] != ""
