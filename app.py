
import streamlit as st
import pymupdf
import pandas as pd
import re

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Explainable AI Resume Intelligence",
    page_icon="🧠",
    layout="wide"
)

# =====================================================
# 2. SKILL TAXONOMY
# =====================================================

SKILL_TAXONOMY = {

    "Programming Languages": [
        "Python", "Java", "C", "C++", "JavaScript", "R"
    ],

    "Data Analysis": [
        "Pandas", "NumPy", "Data Analysis",
        "Data Cleaning", "Data Preprocessing",
        "Exploratory Data Analysis", "EDA"
    ],

    "Data Visualization": [
        "Tableau", "Power BI", "Matplotlib",
        "Seaborn", "Plotly"
    ],

    "Machine Learning": [
        "Machine Learning", "Deep Learning",
        "Scikit-learn", "TensorFlow", "PyTorch",
        "Random Forest", "Decision Tree",
        "Logistic Regression", "NLP"
    ],

    "Databases": [
        "SQL", "MySQL", "PostgreSQL",
        "SQLite", "MongoDB"
    ],

    "Web Development": [
        "HTML", "CSS", "React", "Node.js",
        "Express.js", "Flask", "Streamlit"
    ],

    "Tools and Platforms": [
        "Git", "GitHub", "Jupyter Notebook",
        "VS Code", "Excel"
    ],

    "Statistical Analysis": [
        "Statistics", "Hypothesis Testing",
        "Regression Analysis", "Probability"
    ]
}


# =====================================================
# 3. RESUME PDF PARSER
# =====================================================

def extract_resume_text(pdf_file):

    try:

        with pymupdf.open(
            stream=pdf_file.getvalue(),
            filetype="pdf"
        ) as document:

            pages = []

            for page_number, page in enumerate(
                document, start=1
            ):

                pages.append({
                    "page": page_number,
                    "text": page.get_text("text").strip()
                })

            full_text = "\n\n".join(
                page["text"] for page in pages
            )

            return full_text, pages, len(document)

    except Exception as error:

        raise ValueError(
            f"Unable to process PDF: {error}"
        )


# =====================================================
# 4. TEXT PREPROCESSING
# =====================================================

def preprocess_text(text):

    text = re.sub(r'\s+', ' ', text)

    text = re.sub(
        r'[^\w\s@.+#/-]',
        ' ',
        text
    )

    return text.strip()


# =====================================================
# 5. SKILL EXTRACTION
# =====================================================

def extract_skills(text):

    results = []

    sentences = re.split(
        r'(?<=[.!?])\s+|\n+',
        text
    )

    for category, skills in SKILL_TAXONOMY.items():

        for skill in skills:

            pattern = (
                r'(?<!\w)'
                + re.escape(skill)
                + r'(?!\w)'
            )

            evidence = []

            for sentence in sentences:

                if re.search(
                    pattern,
                    sentence,
                    re.IGNORECASE
                ):

                    evidence.append(sentence.strip())

            if evidence:

                results.append({
                    "Category": category,
                    "Skill": skill,
                    "Evidence": " | ".join(evidence)
                })

    return results


# =====================================================
# 6. JOB DESCRIPTION ANALYSIS
# =====================================================

def analyze_job_description(job_text):

    results = []

    sentences = re.split(
        r'(?<=[.!?])\s+|\n+',
        job_text
    )

    preferred_keywords = [
        "preferred",
        "preferably",
        "nice to have",
        "good to have",
        "bonus",
        "desirable",
        "plus"
    ]

    for category, skills in SKILL_TAXONOMY.items():

        for skill in skills:

            pattern = (
                r'(?<!\w)'
                + re.escape(skill)
                + r'(?!\w)'
            )

            for sentence in sentences:

                if re.search(
                    pattern,
                    sentence,
                    re.IGNORECASE
                ):

                    sentence_lower = sentence.lower()

                    requirement_type = "Required"

                    if any(
                        keyword in sentence_lower
                        for keyword in preferred_keywords
                    ):

                        requirement_type = "Preferred"

                    results.append({

                        "Category": category,

                        "Skill": skill,

                        "Requirement": requirement_type,

                        "Evidence": sentence.strip()

                    })

                    break

    return results


# =====================================================
# 7. APPLICATION HEADER
# =====================================================

st.title("🧠 Explainable AI Resume Intelligence")

st.markdown("""
### Semantic Job Matching | Skill Gap Analysis | Career Recommendations

An AI-powered platform that analyses resumes, evaluates
job compatibility, identifies missing skills and provides
explainable career recommendations.
""")

st.divider()


# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🧠 Resume Intelligence")

st.sidebar.caption(
    "AI-powered Resume Analysis Platform"
)

page = st.sidebar.radio(
    "Choose a Module",
    [
        "Home",
        "Resume Analysis",
        "Skill Extraction",
        "Job Analysis",
        "Job Matching",
        "Skill Gap Analysis",
        "Career Recommendations"
    ]
)


# =====================================================
# 9. HOME PAGE
# =====================================================

if page == "Home":

    st.subheader("Welcome to Resume Intelligence AI")

    st.write("""
    Analyse your resume against job requirements,
    identify your professional strengths and discover
    opportunities for career improvement.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Core Technology", "NLP")
    col2.metric("Matching Approach", "Semantic AI")
    col3.metric("Analysis", "Explainable AI")

    st.divider()

    st.subheader("Application Modules")

    st.write("""
    - Resume Analysis: Extract resume information.
    - Skill Extraction: Identify candidate skills.
    - Job Analysis: Understand job requirements.
    - Job Matching: Compare candidate and job profiles.
    - Skill Gap Analysis: Identify missing skills.
    - Career Recommendations: Suggest career opportunities.
    """)


# =====================================================
# 10. RESUME ANALYSIS
# =====================================================

elif page == "Resume Analysis":

    st.subheader("📄 Resume Upload and Analysis")

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf"]
    )

    if uploaded_file:

        st.success(
            f"Uploaded: {uploaded_file.name}"
        )

        if st.button(
            "Extract Resume Information",
            type="primary"
        ):

            try:

                with st.spinner("Processing resume..."):

                    resume_text, pages, page_count = (
                        extract_resume_text(uploaded_file)
                    )

                if not resume_text.strip():

                    st.warning(
                        "No readable text found. "
                        "This PDF may require OCR."
                    )

                    st.session_state.pop(
                        "resume_text", None
                    )

                    st.session_state.pop(
                        "extracted_skills", None
                    )

                else:

                    st.session_state["resume_text"] = resume_text

                    st.session_state["resume_pages"] = pages

                    st.session_state["resume_filename"] = (
                        uploaded_file.name
                    )

                    st.session_state.pop(
                        "extracted_skills", None
                    )

                    st.success("Resume extracted successfully!")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Pages", page_count)

                    col2.metric(
                        "Words",
                        len(resume_text.split())
                    )

                    col3.metric(
                        "Characters",
                        len(resume_text)
                    )

            except ValueError as error:

                st.error(str(error))

    if "resume_text" in st.session_state:

        st.subheader("Extracted Resume Content")

        st.text_area(
            "Resume Text",
            value=st.session_state["resume_text"],
            height=350
        )

        st.download_button(
            "Download Extracted Text",
            data=st.session_state["resume_text"],
            file_name="extracted_resume.txt",
            mime="text/plain"
        )


# =====================================================
# 11. SKILL EXTRACTION
# =====================================================

elif page == "Skill Extraction":

    st.subheader("🧠 Intelligent Skill Extraction")

    if "resume_text" not in st.session_state:

        st.warning(
            "Upload and extract a resume first."
        )

    else:

        if st.button(
            "Extract Skills",
            type="primary"
        ):

            st.session_state["extracted_skills"] = (
                extract_skills(
                    st.session_state["resume_text"]
                )
            )

        if "extracted_skills" in st.session_state:

            skills = st.session_state["extracted_skills"]

            if skills:

                df = pd.DataFrame(skills)

                col1, col2 = st.columns(2)

                col1.metric(
                    "Identified Skills",
                    len(df)
                )

                col2.metric(
                    "Categories",
                    df["Category"].nunique()
                )

                st.dataframe(
                    df[["Category", "Skill"]],
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Skill Evidence")

                for _, row in df.iterrows():

                    with st.expander(row["Skill"]):

                        st.write(row["Evidence"])

                st.download_button(
                    "Download Skills CSV",
                    df.to_csv(index=False),
                    "extracted_skills.csv",
                    "text/csv"
                )

            else:

                st.warning(
                    "No matching skills found."
                )


# =====================================================
# 12. JOB ANALYSIS
# =====================================================

elif page == "Job Analysis":

    st.subheader("💼 Intelligent Job Description Analyzer")

    st.write("""
    Paste a job description to identify its technical
    requirements and classify skills as required or preferred.
    """)

    job_text = st.text_area(
        "Enter Job Description",
        value=st.session_state.get(
            "job_description", ""
        ),
        height=300,
        placeholder="Paste a complete job description..."
    )

    if st.button(
        "Analyse Job Requirements",
        type="primary"
    ):

        if not job_text.strip():

            st.warning(
                "Please enter a job description."
            )

        else:

            results = analyze_job_description(job_text)

            st.session_state["job_description"] = job_text

            st.session_state["job_requirements"] = results

            if results:

                st.success(
                    f"Identified {len(results)} job skill requirements."
                )

            else:

                st.warning(
                    "No skills from our current taxonomy were identified."
                )

    if "job_requirements" in st.session_state:

        results = st.session_state["job_requirements"]

        if results:

            df = pd.DataFrame(results)

            st.divider()

            st.subheader("Job Requirement Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Requirements",
                len(df)
            )

            col2.metric(
                "Required Skills",
                len(df[df["Requirement"] == "Required"])
            )

            col3.metric(
                "Preferred Skills",
                len(df[df["Requirement"] == "Preferred"])
            )

            st.subheader("Extracted Job Skills")

            st.dataframe(
                df[[
                    "Category",
                    "Skill",
                    "Requirement"
                ]],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Requirement Evidence")

            for _, row in df.iterrows():

                with st.expander(
                    f"{row['Skill']} — {row['Requirement']}"
                ):

                    st.write(row["Evidence"])

            st.download_button(
                "Download Job Requirements CSV",
                df.to_csv(index=False),
                "job_requirements.csv",
                "text/csv"
            )


# =====================================================
# 13. JOB MATCHING
# =====================================================

elif page == "Job Matching":

    st.subheader("🔗 Semantic Job Matching")

    st.info("""
    The semantic matching engine will be implemented
    in the next development phase.

    It will compare the extracted resume and job
    description using Sentence Transformers.
    """)

    if "resume_text" not in st.session_state:

        st.warning("Upload a resume first.")

    elif "job_description" not in st.session_state:

        st.warning("Analyse a job description first.")

    else:

        st.success(
            "Resume and job description are ready for matching."
        )


# =====================================================
# 14. SKILL GAP ANALYSIS
# =====================================================

elif page == "Skill Gap Analysis":

    st.subheader("🎯 Skill Gap Analysis")

    st.info("""
    This module will identify matching, partially matching
    and missing skills by comparing the resume with
    extracted job requirements.
    """)


# =====================================================
# 15. CAREER RECOMMENDATIONS
# =====================================================

elif page == "Career Recommendations":

    st.subheader("🚀 Career Recommendations")

    st.info("""
    This module will generate career recommendations
    and personalised skill development suggestions.
    """)


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "Explainable AI Resume Intelligence | "
    "Python | NLP | Sentence Transformers | Streamlit"
)
