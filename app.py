
import streamlit as st
import pymupdf

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Resume Intelligence AI",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------------------
# APPLICATION HEADER
# -----------------------------------------

st.title("🧠 Explainable AI Resume Intelligence")

st.markdown("""
### Semantic Job Matching | Skill Gap Analysis | Career Recommendations

An AI-powered platform that analyses resumes, evaluates job compatibility,
identifies missing skills and provides explainable career recommendations.
""")

st.divider()

# -----------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a Module",
    [
        "Home",
        "Resume Analysis",
        "Job Matching",
        "Skill Gap Analysis",
        "Career Recommendations"
    ]
)

# -----------------------------------------
# RESUME PARSER FUNCTION
# -----------------------------------------

def extract_resume_text(pdf_file):

    pdf_bytes = pdf_file.getvalue()

    try:

        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as document:

            extracted_pages = []

            for page_number, page in enumerate(document, start=1):

                page_text = page.get_text("text")

                extracted_pages.append({
                    "page": page_number,
                    "text": page_text.strip()
                })

            full_text = "\n\n".join(
                page["text"] for page in extracted_pages
            )

            return full_text, extracted_pages, len(document)

    except Exception as error:

        raise ValueError(
            f"Unable to process this PDF: {error}"
        )


# -----------------------------------------
# HOME PAGE
# -----------------------------------------

if page == "Home":

    st.subheader("Welcome to Resume Intelligence AI")

    st.write("""
    Upload your resume and analyse how well your professional
    profile aligns with your desired job role.

    Our intelligent system will identify your strengths,
    missing skills and opportunities for improvement.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Technology", "NLP")
    col2.metric("Core Feature", "Semantic Matching")
    col3.metric("Analysis", "Explainable AI")

    st.info(
        "Get started by selecting Resume Analysis from the sidebar."
    )


# -----------------------------------------
# RESUME ANALYSIS
# -----------------------------------------

elif page == "Resume Analysis":

    st.subheader("📄 Resume Upload and Analysis")

    st.write(
        "Upload your resume in PDF format to extract its contents."
    )

    uploaded_file = st.file_uploader(
        "Choose your resume",
        type=["pdf"],
        help="Upload a text-based PDF resume."
    )

    if uploaded_file is not None:

        st.success(
            f"Uploaded successfully: {uploaded_file.name}"
        )

        if st.button("Extract Resume Information"):

            with st.spinner("Extracting resume contents..."):

                try:

                    resume_text, pages, page_count = (
                        extract_resume_text(uploaded_file)
                    )

                    if not resume_text.strip():

                        st.warning(
                            "No readable text was found. "
                            "This PDF may contain scanned images. "
                            "OCR support can be added later."
                        )

                    else:

                        st.session_state["resume_text"] = resume_text

                        st.session_state["resume_pages"] = pages

                        st.session_state["resume_filename"] = (
                            uploaded_file.name
                        )

                        st.success(
                            "Resume text extracted successfully!"
                        )

                        # Extraction statistics

                        word_count = len(resume_text.split())

                        char_count = len(resume_text)

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Total Pages",
                            page_count
                        )

                        col2.metric(
                            "Total Words",
                            word_count
                        )

                        col3.metric(
                            "Characters Extracted",
                            char_count
                        )

                except ValueError as error:

                    st.error(str(error))

        # Display extracted resume

        if "resume_text" in st.session_state:

            st.divider()

            st.subheader("Extracted Resume Content")

            with st.expander(
                "View Complete Extracted Text",
                expanded=True
            ):

                st.text_area(
                    "Resume Text",
                    value=st.session_state["resume_text"],
                    height=400
                )

            st.download_button(
                label="Download Extracted Text",
                data=st.session_state["resume_text"],
                file_name="extracted_resume.txt",
                mime="text/plain"
            )

            st.caption(
                "Note: The extracted text is retained in the "
                "current Streamlit session."
            )


# -----------------------------------------
# JOB MATCHING
# -----------------------------------------

elif page == "Job Matching":

    st.subheader("Job Description Analysis")

    job_description = st.text_area(
        "Paste your target job description",
        height=250
    )

    if st.button("Analyse Job Description"):

        if job_description.strip():

            st.session_state["job_description"] = (
                job_description
            )

            st.success("Job description received!")

        else:

            st.warning("Please enter a job description.")


# -----------------------------------------
# SKILL GAP ANALYSIS
# -----------------------------------------

elif page == "Skill Gap Analysis":

    st.subheader("Skill Gap Analysis")

    st.info(
        "Matching and missing skills will appear here "
        "after implementing the analysis engine."
    )


# -----------------------------------------
# CAREER RECOMMENDATIONS
# -----------------------------------------

elif page == "Career Recommendations":

    st.subheader("Career Recommendations")

    st.info(
        "Personalised career recommendations will appear here."
    )
