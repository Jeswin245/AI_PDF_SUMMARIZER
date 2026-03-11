import streamlit as st
import PyPDF2
from transformers import pipeline

st.title("AI PDF Research Paper Summarizer")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:

    pdf_reader = PyPDF2.PdfReader(uploaded_file)

    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + " "  # add space between pages

    if text:
        st.write("Processing PDF...")

        #  Corrected pipeline task for T5
        summarizer = pipeline("text-generation", model="t5-small")

        # Use T5's summarization prefix
        summary = summarizer(
            "summarize: " + text[:1000],  # first 1000 chars for speed
            max_length=150,
            min_length=30,
            do_sample=False
        )

        st.subheader("Summary")
        st.write(summary[0]["generated_text"])
    else:
        st.warning("No extractable text found in the PDF.")