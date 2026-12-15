
import streamlit as st

from src.pdf_processor import extract_pdf_content

st.set_page_config(
    page_title="CloudLit AI",
    page_icon="📚",
    layout="wide"
)

st.title("CloudLit AI")

st.subheader(
    "Cloud-Based Research Paper Intelligence Platform"
)

st.write(
    "Upload scientific research papers and extract their content."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload your research paper",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success("PDF uploaded successfully!")

    st.write("File:", uploaded_file.name)

    result = extract_pdf_content(
        uploaded_file.getvalue()
    )

    if result["success"]:

        st.write("Total pages:", result["total_pages"])

        st.subheader("Extracted Text")

        st.text_area(
            "PDF Content",
            result["full_text"],
            height=350
        )

    else:

        st.error(result["error"])

