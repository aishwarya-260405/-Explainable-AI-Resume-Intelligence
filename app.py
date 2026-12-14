import streamlit as st
import pymupdf
import pandas as pd
import re
import plotly.express as px

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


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

    "Cloud Computing": [
        "Cloud Computing", "AWS", "Azure",
        "Google Cloud", "GCP", "Amazon Web Services"
    ],

    "Statistical Analysis": [
        "Statistics", "Hypothesis Testing",
        "Regression Analysis", "Probability"
    ]
}


# =====================================================
# 3. SEMANTIC MODEL
# =====================================================

@st.cache_resource
def load_semantic_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


# =====================================================
# 4. TEXT PROCESSING
# =====================================================

def preprocess_text(text):

    text = re.sub(r'\s+', ' ', text)

    text = re.sub(
        r'[^\w\s@.+#/-]',
        ' ',
        text
    )

    return text.strip()


def split_into_sentences(text):
    """
    Split extracted document text into compact evidence units.
    Preserve PDF line breaks and bullet boundaries so each skill is
    supported by a short, inspectable resume fragment.
    """
    if not text:
        return []

    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    evidence_units = []

    for line in normalized_text.split("\n"):
        line = re.sub(r"^\s*[•▪◦‣*-]+\s*", "", line)
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        segments = re.split(r"\s+\|\s+", line)

        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", segment)

            for part in parts:
                part = part.strip(" •▪◦‣-\t")
                if part:
                    evidence_units.append(part)

    return list(dict.fromkeys(evidence_units))


# =====================================================
# 5. RESUME PDF PARSER
# =====================================================

def extract_resume_text(pdf_file):

    try:

        with pymupdf.open(
            stream=pdf_file.getvalue(),
            filetype="pdf"
        ) as document:

            pages = []

            for page_number, page in enumerate(
                document,
                start=1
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
# 6. SKILL EXTRACTION
# =====================================================

def extract_precise_skill_evidence(text, skill, max_fragments=2):
    """Return short, directly matched resume fragments for one skill.

    Skills-section lines receive priority. Long narrative fragments are
    deprioritized, and duplicate evidence is removed.
    """
    if not text or not skill:
        return ""

    pattern = re.compile(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", re.IGNORECASE)
    units = split_into_sentences(text)
    candidates = []

    for position, unit in enumerate(units):
        match = pattern.search(unit)
        if not match:
            continue

        fragment = unit.strip()
        # Keep evidence readable without presenting an entire paragraph.
        if len(fragment) > 180:
            start = max(0, match.start() - 65)
            end = min(len(fragment), match.end() + 85)
            fragment = fragment[start:end].strip()
            if start > 0:
                fragment = "…" + fragment
            if end < len(unit):
                fragment += "…"

        lower = unit.casefold()
        skills_section = any(term in lower for term in (
            "skills", "technical skills", "programming skills",
            "tools and technologies", "technical expertise",
            "data analysis —", "data analysis -",
            "data visualization —", "data visualization -",
            "machine learning —", "machine learning -",
            "databases —", "databases -"
        ))
        # A compact label-and-list line is also likely to be a skills
        # inventory even when its heading does not contain the word "skills".
        labelled_skill_list = bool(re.search(r"^[^.!?]{2,45}\s[—–-]\s", unit))
        skills_section = skills_section or labelled_skill_list

        project_evidence = any(term in lower for term in (
            "project", "developed", "built", "implemented",
            "created", "designed", "analysed", "analyzed"
        ))
        # Rank skill-list evidence first, project evidence second, and
        # general profile/summary statements after those.
        evidence_type = 0 if skills_section else (1 if project_evidence else 2)
        score = (evidence_type, len(fragment), position)
        candidates.append((score, fragment))

    candidates.sort(key=lambda item: item[0])

    # If the resume has a dedicated skill-list line for this skill, use
    # that direct evidence rather than adding a generic profile statement.
    skill_list_candidates = [
        fragment for score, fragment in candidates if score[0] == 0
    ]
    if skill_list_candidates:
        candidates = [((0, len(fragment), index), fragment)
                      for index, fragment in enumerate(skill_list_candidates)]
    selected = []
    seen = set()
    for _, fragment in candidates:
        key = re.sub(r"\W+", " ", fragment.casefold()).strip()
        if key and key not in seen:
            selected.append(fragment)
            seen.add(key)
        if len(selected) >= max_fragments:
            break

    return " | ".join(selected)


def extract_skills(text):

    results = []

    sentences = split_into_sentences(text)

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

                    evidence.append(sentence)

            if evidence:

                results.append({

                    "Category": category,

                    "Skill": skill,

                    "Evidence": " | ".join(evidence)

                })

    return results


# =====================================================
# 7. JOB REQUIREMENT CLASSIFICATION
# =====================================================

def classify_requirement(sentence):

    sentence_lower = sentence.lower()

    preferred_patterns = [
        r'\bpreferred\b',
        r'\bpreferably\b',
        r'\bnice to have\b',
        r'\bgood to have\b',
        r'\bbonus\b',
        r'\bdesirable\b',
        r'\bplus\b',
        r'\badvantageous\b',
        r'\bwould be beneficial\b'
    ]

    for pattern in preferred_patterns:

        if re.search(pattern, sentence_lower):

            return "Preferred"

    return "Required"


# =====================================================
# 8. JOB DESCRIPTION ANALYSIS
# =====================================================

def analyze_job_description(job_text):

    results = []

    sentences = split_into_sentences(job_text)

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

                    requirement_type = classify_requirement(
                        sentence
                    )

                    results.append({

                        "Category": category,

                        "Skill": skill,

                        "Requirement": requirement_type,

                        "Evidence": sentence

                    })

                    break

    return results


# =====================================================
# 9. RESUME SENTENCE EXTRACTION
# =====================================================

def get_resume_sentences(resume_text):

    sentences = split_into_sentences(resume_text)

    return [
        sentence
        for sentence in sentences
        if len(sentence.split()) >= 3
    ]


# =====================================================
# 10. SEMANTIC JOB MATCHING
# =====================================================

def semantic_job_matching(
    resume_text,
    job_requirements,
    model
):

    resume_sentences = get_resume_sentences(
        resume_text
    )

    if not resume_sentences:

        return [], 0

    resume_embeddings = model.encode(
        resume_sentences,
        convert_to_numpy=True
    )

    matching_results = []

    for requirement in job_requirements:

        skill = requirement["Skill"]

        job_evidence = requirement["Evidence"]

        job_embedding = model.encode(
            [job_evidence],
            convert_to_numpy=True
        )

        similarity_scores = cosine_similarity(
            job_embedding,
            resume_embeddings
        )[0]

        best_index = similarity_scores.argmax()

        best_score = float(
            similarity_scores[best_index]
        )

        best_evidence = resume_sentences[best_index]

        exact_pattern = (
            r'(?<!\w)'
            + re.escape(skill)
            + r'(?!\w)'
        )

        exact_match = bool(
            re.search(
                exact_pattern,
                resume_text,
                re.IGNORECASE
            )
        )

        if exact_match:

            match_status = "Exact Skill Match"

            explanation = (
                f"The resume explicitly mentions {skill}."
            )

        elif best_score >= 0.55:

            match_status = "Potential Semantic Match"

            explanation = (
                "Related resume content was identified "
                "through semantic similarity. "
                "Manual verification is recommended."
            )

        else:

            match_status = "No Strong Evidence"

            explanation = (
                "No sufficiently similar resume evidence "
                "was identified."
            )

        matching_results.append({

            "Skill": skill,

            "Requirement": requirement["Requirement"],

            "Match Status": match_status,

            "Similarity Score": round(
                best_score * 100,
                2
            ),

            "Resume Evidence": best_evidence,

            "Job Evidence": job_evidence,

            "Explanation": explanation

        })

    if matching_results:

        overall_similarity = sum(
            result["Similarity Score"]
            for result in matching_results
        ) / len(matching_results)

    else:

        overall_similarity = 0

    return matching_results, round(
        overall_similarity,
        2
    )


# =====================================================
# 11. SKILL GAP ANALYSIS ENGINE
# =====================================================

def analyze_skill_gaps(matching_results):

    gap_results = []

    for result in matching_results:

        match_status = result["Match Status"]

        requirement = result["Requirement"]

        if match_status == "Exact Skill Match":

            gap_status = "Matched"

            priority = "No Gap"

        elif match_status == "Potential Semantic Match":

            gap_status = "Needs Verification"

            priority = (
                "Review"
                if requirement == "Required"
                else "Optional Review"
            )

        else:

            gap_status = "Missing"

            priority = (
                "High Priority"
                if requirement == "Required"
                else "Low Priority"
            )

        gap_results.append({

            "Skill": result["Skill"],

            "Requirement": requirement,

            "Gap Status": gap_status,

            "Priority": priority,

            "Similarity Score": result["Similarity Score"],

            "Resume Evidence": result["Resume Evidence"],

            "Job Evidence": result["Job Evidence"]

        })

    return gap_results




# =====================================================
# 12. CAREER RECOMMENDATION ENGINE
# =====================================================

ROLE_PROFILES = {
    "Data Analyst": {
        "required": ["Python", "SQL", "Pandas", "Data Analysis", "Statistics"],
        "preferred": ["Excel", "Tableau", "Power BI", "NumPy", "Data Cleaning"],
        "description": "Works with data to identify trends, answer business questions and support evidence-based decisions.",
        "learning": {
            "SQL": "Practise joins, aggregations, subqueries and window functions.",
            "Python": "Strengthen Python fundamentals and practical data-analysis workflows.",
            "Pandas": "Work with filtering, grouping, merging, missing values and time-series data.",
            "Statistics": "Revise descriptive statistics, probability, hypothesis testing and regression.",
            "Tableau": "Build interactive dashboards and practise calculated fields and data storytelling.",
            "Power BI": "Learn data modelling, Power Query, DAX and dashboard design.",
            "Excel": "Practise pivot tables, lookup functions, charts and data cleaning.",
            "NumPy": "Build confidence with arrays, vectorisation and numerical operations.",
            "Data Cleaning": "Practise handling duplicates, missing values, inconsistent formats and outliers."
        }
    },
    "Business Analyst": {
        "required": ["SQL", "Excel", "Data Analysis", "Statistics"],
        "preferred": ["Power BI", "Tableau", "Python", "Data Cleaning", "Git"],
        "description": "Translates business needs and data into insights, requirements and recommendations for stakeholders.",
        "learning": {
            "SQL": "Practise querying relational data, joins and aggregations.",
            "Excel": "Develop advanced spreadsheet analysis, pivot tables and lookup skills.",
            "Data Analysis": "Practise turning business questions into measurable analyses.",
            "Statistics": "Learn descriptive statistics, sampling and interpreting trends.",
            "Power BI": "Create KPI dashboards and learn basic DAX measures.",
            "Tableau": "Build clear visual reports and communicate insights.",
            "Python": "Use Python for repeatable analysis and data preparation.",
            "Data Cleaning": "Learn to validate and standardise business datasets.",
            "Git": "Learn version control basics for collaborative analytical work."
        }
    },
    "BI Analyst": {
        "required": ["SQL", "Power BI", "Excel", "Data Analysis"],
        "preferred": ["Tableau", "Python", "Pandas", "Statistics", "Data Cleaning"],
        "description": "Develops reports and dashboards that help teams monitor performance and make operational decisions.",
        "learning": {
            "SQL": "Practise joins, CTEs, aggregations and window functions.",
            "Power BI": "Learn Power Query, data modelling, DAX and interactive report design.",
            "Excel": "Practise pivot tables, formulas and structured reporting.",
            "Data Analysis": "Develop KPI analysis and business performance interpretation.",
            "Tableau": "Build dashboards and practise visual storytelling.",
            "Python": "Automate repetitive data preparation and reporting tasks.",
            "Pandas": "Practise cleaning, transforming and combining datasets.",
            "Statistics": "Understand distributions, averages, variation and trends.",
            "Data Cleaning": "Build repeatable checks for quality and consistency."
        }
    },
    "Data Scientist": {
        "required": ["Python", "Pandas", "NumPy", "Statistics", "Machine Learning"],
        "preferred": ["Scikit-learn", "SQL", "Deep Learning", "NLP", "Matplotlib"],
        "description": "Combines programming, statistics and machine learning to investigate data and build predictive models.",
        "learning": {
            "Python": "Strengthen programming, functions, data structures and reusable workflows.",
            "Pandas": "Practise feature preparation, joins, grouping and missing-data handling.",
            "NumPy": "Learn numerical computing, array operations and vectorisation.",
            "Statistics": "Study probability, distributions, inference and regression.",
            "Machine Learning": "Practise supervised and unsupervised learning with sound validation.",
            "Scikit-learn": "Build preprocessing pipelines and evaluate models using appropriate metrics.",
            "SQL": "Practise extracting and aggregating data from relational databases.",
            "Deep Learning": "Learn neural-network fundamentals and when deep learning is appropriate.",
            "NLP": "Explore text preprocessing, embeddings and text classification.",
            "Matplotlib": "Create clear exploratory plots and communicate model results."
        }
    },
    "Machine Learning Engineer": {
        "required": ["Python", "Machine Learning", "Scikit-learn", "Git"],
        "preferred": ["TensorFlow", "PyTorch", "SQL", "Cloud Computing", "Docker"],
        "description": "Builds, evaluates and integrates machine-learning systems into reliable software workflows.",
        "learning": {
            "Python": "Develop maintainable Python code, testing habits and reusable modules.",
            "Machine Learning": "Understand model selection, validation, feature engineering and evaluation.",
            "Scikit-learn": "Build end-to-end pipelines and practise model persistence.",
            "Git": "Use branching, commits and collaborative version-control workflows.",
            "TensorFlow": "Learn tensor operations, neural networks and model training workflows.",
            "PyTorch": "Practise tensors, datasets, training loops and model evaluation.",
            "SQL": "Learn to retrieve and prepare structured training data.",
            "Cloud Computing": "Study cloud storage, compute services and basic deployment concepts.",
            "Docker": "Learn container fundamentals and reproducible application environments."
        }
    },
    "Python Developer": {
        "required": ["Python", "Git", "SQL"],
        "preferred": ["Flask", "Streamlit", "HTML", "CSS", "JavaScript", "SQLite"],
        "description": "Develops Python applications, services and automation tools, often integrating databases and APIs.",
        "learning": {
            "Python": "Practise modular design, exception handling, testing and object-oriented programming.",
            "Git": "Use version control consistently and maintain clear project histories.",
            "SQL": "Learn relational modelling, joins and safe database operations.",
            "Flask": "Build REST endpoints, templates and application integrations.",
            "Streamlit": "Create data applications with reusable components and session state.",
            "HTML": "Understand semantic page structure and accessible forms.",
            "CSS": "Practise responsive layouts and basic interface styling.",
            "JavaScript": "Learn browser fundamentals and client-side interactions.",
            "SQLite": "Practise schema design, queries and database integration."
        }
    },
    "Data Engineer": {
        "required": ["Python", "SQL", "Data Cleaning"],
        "preferred": ["Pandas", "Git", "Cloud Computing", "AWS", "PostgreSQL", "MongoDB"],
        "description": "Builds data pipelines and manages the movement, transformation and availability of data.",
        "learning": {
            "Python": "Practise reliable scripts, modular code and data-processing workflows.",
            "SQL": "Strengthen joins, CTEs, window functions and query optimisation basics.",
            "Data Cleaning": "Learn validation, schema consistency and handling imperfect source data.",
            "Pandas": "Practise transforming and combining structured datasets.",
            "Git": "Use version control for pipeline code and collaboration.",
            "Cloud Computing": "Understand cloud storage, compute and data-service fundamentals.",
            "AWS": "Explore core storage, compute and managed data-service concepts.",
            "PostgreSQL": "Practise relational database design and query performance basics.",
            "MongoDB": "Understand document databases and when flexible schemas are useful."
        }
    }
}


def build_career_recommendations(resume_text):
    """Create transparent role-fit estimates from explicitly detected resume skills."""
    extracted = extract_skills(resume_text)
    evidence_by_skill = {}

    for item in extracted:
        skill_key = item["Skill"].casefold()
        precise_evidence = extract_precise_skill_evidence(
            resume_text, item["Skill"], max_fragments=2
        )
        evidence_by_skill.setdefault(
            skill_key, precise_evidence or item["Evidence"]
        )

    recommendations = []

    for role, profile in ROLE_PROFILES.items():
        required = profile["required"]
        preferred = profile["preferred"]

        matched_required = [s for s in required if s.casefold() in evidence_by_skill]
        missing_required = [s for s in required if s.casefold() not in evidence_by_skill]
        matched_preferred = [s for s in preferred if s.casefold() in evidence_by_skill]
        missing_preferred = [s for s in preferred if s.casefold() not in evidence_by_skill]

        required_coverage = len(matched_required) / len(required) if required else 0
        preferred_coverage = len(matched_preferred) / len(preferred) if preferred else 0
        score = round((0.8 * required_coverage + 0.2 * preferred_coverage) * 100, 1)

        recommendations.append({
            "Role": role,
            "Description": profile["description"],
            "Compatibility": score,
            "Required Matched": matched_required,
            "Required Missing": missing_required,
            "Preferred Matched": matched_preferred,
            "Preferred Missing": missing_preferred,
            "Evidence": {
                skill: evidence_by_skill[skill.casefold()]
                for skill in matched_required + matched_preferred
            },
            "Learning": profile["learning"]
        })

    return sorted(recommendations, key=lambda item: item["Compatibility"], reverse=True)



# =====================================================
# 12. APPLICATION HEADER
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
# 13. SIDEBAR NAVIGATION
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
# 14. HOME PAGE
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
# 15. RESUME ANALYSIS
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
                        "resume_text",
                        None
                    )

                    st.session_state.pop(
                        "extracted_skills",
                        None
                    )

                else:

                    st.session_state["resume_text"] = resume_text

                    st.session_state["resume_pages"] = pages

                    st.session_state["resume_filename"] = (
                        uploaded_file.name
                    )

                    st.session_state.pop(
                        "extracted_skills",
                        None
                    )

                    st.session_state.pop(
                        "matching_results",
                        None
                    )

                    st.session_state.pop(
                        "skill_gap_results",
                        None
                    )

                    st.session_state.pop(
                        "career_recommendations",
                        None
                    )

                    st.success(
                        "Resume extracted successfully!"
                    )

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
# 16. SKILL EXTRACTION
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
# 17. JOB ANALYSIS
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
            "job_description",
            ""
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

            st.session_state.pop(
                "matching_results",
                None
            )

            st.session_state.pop(
                "skill_gap_results",
                None
            )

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
# 18. SEMANTIC JOB MATCHING
# =====================================================

elif page == "Job Matching":

    st.subheader("🔗 Semantic Job Matching Engine")

    st.write("""
    Compare resume evidence against individual job requirements
    using Sentence Transformers and cosine similarity.
    """)

    if "resume_text" not in st.session_state:

        st.warning(
            "Upload and extract a resume first."
        )

    elif "job_requirements" not in st.session_state:

        st.warning(
            "Analyse a job description first."
        )

    elif not st.session_state["job_requirements"]:

        st.warning(
            "No job requirements were extracted."
        )

    else:

        st.success(
            "Resume and job requirements are ready for matching."
        )

        if st.button(
            "Run Semantic Matching",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Loading AI model and analysing resume..."
                ):

                    model = load_semantic_model()

                    results, overall_similarity = (
                        semantic_job_matching(
                            st.session_state["resume_text"],
                            st.session_state["job_requirements"],
                            model
                        )
                    )

                    st.session_state["matching_results"] = results

                    st.session_state["overall_similarity"] = (
                        overall_similarity
                    )

                    st.session_state.pop(
                        "skill_gap_results",
                        None
                    )

            except Exception as error:

                st.error(
                    f"Semantic matching failed: {error}"
                )

        if "matching_results" in st.session_state:

            results = st.session_state["matching_results"]

            overall_similarity = (
                st.session_state["overall_similarity"]
            )

            if results:

                df = pd.DataFrame(results)

                st.divider()

                st.subheader("Matching Overview")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Average Semantic Similarity",
                    f"{overall_similarity}%"
                )

                exact_matches = len(
                    df[
                        df["Match Status"] == "Exact Skill Match"
                    ]
                )

                col2.metric(
                    "Exact Skill Matches",
                    exact_matches
                )

                col3.metric(
                    "Job Requirements",
                    len(df)
                )

                st.progress(
                    min(overall_similarity / 100, 1.0)
                )

                st.caption(
                    "Similarity is a textual relevance indicator, "
                    "not a validated hiring score."
                )

                st.subheader("Requirement-wise Matching Results")

                st.dataframe(
                    df[[
                        "Skill",
                        "Requirement",
                        "Match Status",
                        "Similarity Score"
                    ]],
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Explainable Matching Evidence")

                for _, row in df.iterrows():

                    with st.expander(
                        f"{row['Skill']} — {row['Match Status']}"
                    ):

                        st.write(
                            f"**Requirement:** {row['Requirement']}"
                        )

                        st.write(
                            f"**Similarity:** {row['Similarity Score']}%"
                        )

                        st.info(row["Job Evidence"])

                        st.success(row["Resume Evidence"])

                        st.write(row["Explanation"])

                st.download_button(
                    "Download Semantic Matching Report",
                    df.to_csv(index=False),
                    "semantic_matching_report.csv",
                    "text/csv"
                )


# =====================================================
# 19. SKILL GAP ANALYSIS
# =====================================================

elif page == "Skill Gap Analysis":

    st.subheader("🎯 Intelligent Skill Gap Analysis")

    st.write("""
    Identify the skills that match your resume,
    skills that need verification and missing job requirements.
    """)

    if "matching_results" not in st.session_state:

        st.warning(
            "Please run Semantic Job Matching first."
        )

    elif not st.session_state["matching_results"]:

        st.warning(
            "No matching results are available."
        )

    else:

        if st.button(
            "Generate Skill Gap Report",
            type="primary"
        ):

            gaps = analyze_skill_gaps(
                st.session_state["matching_results"]
            )

            st.session_state["skill_gap_results"] = gaps

        if "skill_gap_results" in st.session_state:

            gaps = st.session_state["skill_gap_results"]

            df = pd.DataFrame(gaps)

            st.divider()

            st.subheader("Skill Gap Overview")

            total = len(df)

            matched = len(
                df[df["Gap Status"] == "Matched"]
            )

            verification = len(
                df[df["Gap Status"] == "Needs Verification"]
            )

            missing = len(
                df[df["Gap Status"] == "Missing"]
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Skills", total)

            col2.metric("Matched", matched)

            col3.metric("Needs Verification", verification)

            col4.metric("Missing", missing)

            if total > 0:

                coverage = round(
                    (matched / total) * 100,
                    2
                )

                st.metric(
                    "Exact Skill Coverage",
                    f"{coverage}%"
                )

                st.progress(coverage / 100)

            st.divider()

            st.subheader("Skill Gap Distribution")

            chart_data = pd.DataFrame({

                "Status": [
                    "Matched",
                    "Needs Verification",
                    "Missing"
                ],

                "Count": [
                    matched,
                    verification,
                    missing
                ]

            })

            fig = px.pie(
                chart_data,
                names="Status",
                values="Count",
                hole=0.45,
                title="Resume Skill Coverage"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            st.subheader("Requirement-wise Gap Analysis")

            st.dataframe(
                df[[
                    "Skill",
                    "Requirement",
                    "Gap Status",
                    "Priority",
                    "Similarity Score"
                ]],
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Priority Skill Gaps")

            high_priority = df[
                df["Priority"] == "High Priority"
            ]

            if not high_priority.empty:

                for _, row in high_priority.iterrows():

                    with st.expander(
                        f"🔴 {row['Skill']} — Required"
                    ):

                        st.write(
                            "**Job Evidence:**"
                        )

                        st.info(row["Job Evidence"])

                        st.write(
                            "**Resume Evidence:**"
                        )

                        st.write(row["Resume Evidence"])

                        st.write(
                            "This required skill was not explicitly "
                            "identified in your resume. Consider "
                            "developing and demonstrating this skill."
                        )

            else:

                st.success(
                    "No high-priority missing required skills "
                    "were identified."
                )

            st.subheader("Skills Requiring Verification")

            verification_skills = df[
                df["Gap Status"] == "Needs Verification"
            ]

            if not verification_skills.empty:

                for _, row in verification_skills.iterrows():

                    st.warning(
                        f"{row['Skill']}: Review the resume evidence "
                        "to confirm whether it demonstrates this skill."
                    )

            else:

                st.success(
                    "No potential semantic matches require verification."
                )

            st.divider()

            st.subheader("Required vs Preferred Gaps")

            required_gaps = df[
                (df["Requirement"] == "Required")
                & (df["Gap Status"] == "Missing")
            ]

            preferred_gaps = df[
                (df["Requirement"] == "Preferred")
                & (df["Gap Status"] == "Missing")
            ]

            col1, col2 = st.columns(2)

            col1.metric(
                "Missing Required Skills",
                len(required_gaps)
            )

            col2.metric(
                "Missing Preferred Skills",
                len(preferred_gaps)
            )

            st.download_button(
                "Download Skill Gap Report",
                df.to_csv(index=False),
                "skill_gap_analysis.csv",
                "text/csv"
            )


# =====================================================
# 20. CAREER RECOMMENDATIONS
# =====================================================

elif page == "Career Recommendations":

    st.subheader("🚀 AI-Powered Career Recommendations")

    st.write("""
    Explore career paths based on the skills explicitly identified
    in your resume. Each recommendation includes its supporting
    evidence, missing requirements and suggested learning priorities.
    """)

    st.caption(
        "Resume evidence is displayed as shorter line-level or sentence-level "
        "text fragments to make each detected skill easier to verify."
    )

    if "resume_text" not in st.session_state:
        st.warning("Upload and extract your resume in the Resume Analysis module first.")

    elif not st.session_state["resume_text"].strip():
        st.warning("The current resume does not contain readable text. Please upload another PDF.")

    else:
        if st.button("Generate Career Recommendations", type="primary"):
            with st.spinner("Evaluating your resume skills against career profiles..."):
                recommendations = build_career_recommendations(
                    st.session_state["resume_text"]
                )
                st.session_state["career_recommendations"] = recommendations

        if "career_recommendations" in st.session_state:
            recommendations = st.session_state["career_recommendations"]

            if recommendations:
                st.caption(
                    "Scoring method: 80% required-skill coverage + 20% preferred-skill "
                    "coverage. This is a transparent heuristic, not a probability of "
                    "getting hired or a validated measure of job performance."
                )

                best_role = recommendations[0]
                top_col1, top_col2 = st.columns([2, 1])

                with top_col1:
                    st.success(f"Top skill-aligned role: **{best_role['Role']}**")
                    st.write(best_role["Description"])

                with top_col2:
                    st.metric("Heuristic Skill Coverage", f"{best_role['Compatibility']}%")

                st.divider()
                st.subheader("Career Role Compatibility")

                chart_df = pd.DataFrame([
                    {"Role": item["Role"], "Skill Coverage": item["Compatibility"]}
                    for item in recommendations
                ])

                chart = px.bar(
                    chart_df.sort_values("Skill Coverage", ascending=True),
                    x="Skill Coverage",
                    y="Role",
                    orientation="h",
                    range_x=[0, 100],
                    text="Skill Coverage",
                    title="Resume Skill Coverage by Career Role"
                )
                chart.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(chart, use_container_width=True)

                st.divider()
                st.subheader("Role-wise Explainable Recommendations")

                for index, item in enumerate(recommendations):
                    label = f"{item['Role']} — {item['Compatibility']}% skill coverage"
                    with st.expander(label, expanded=(index == 0)):
                        st.write(item["Description"])

                        st.progress(item["Compatibility"] / 100)

                        c1, c2 = st.columns(2)
                        c1.metric("Required Skills Matched",
                                  f"{len(item['Required Matched'])}/{len(ROLE_PROFILES[item['Role']]['required'])}")
                        c2.metric("Preferred Skills Matched",
                                  f"{len(item['Preferred Matched'])}/{len(ROLE_PROFILES[item['Role']]['preferred'])}")

                        st.markdown("**Required skills identified in your resume**")
                        if item["Required Matched"]:
                            st.success(", ".join(item["Required Matched"]))
                        else:
                            st.info("No required skills from this role profile were explicitly identified.")

                        st.markdown("**Required skills not identified**")
                        if item["Required Missing"]:
                            st.warning(", ".join(item["Required Missing"]))
                        else:
                            st.success("All required skills in this role profile were identified.")

                        st.markdown("**Preferred skills identified**")
                        st.write(", ".join(item["Preferred Matched"]) if item["Preferred Matched"] else "None identified.")

                        st.markdown("**Preferred skills not identified**")
                        st.write(", ".join(item["Preferred Missing"]) if item["Preferred Missing"] else "None.")

                        if item["Evidence"]:
                            st.markdown("**Resume evidence supporting this recommendation**")
                            st.caption("Direct skill-list evidence is prioritised. Project evidence is used when no dedicated skill-list line is available.")
                            for skill, evidence in item["Evidence"].items():
                                with st.container():
                                    st.markdown(f"**{skill}**")
                                    st.caption(evidence)

                        learning_targets = item["Required Missing"] + item["Preferred Missing"]
                        st.markdown("**Suggested learning priorities**")
                        if learning_targets:
                            for skill in learning_targets:
                                guidance = item["Learning"].get(
                                    skill,
                                    f"Build practical knowledge of {skill} and demonstrate it in a project."
                                )
                                priority_label = "Required" if skill in item["Required Missing"] else "Preferred"
                                st.markdown(f"- **{skill} ({priority_label}):** {guidance}")
                        else:
                            st.success("All skills in this role profile were identified. Focus on deeper practical projects and evidence.")

                st.divider()
                st.subheader("Download Career Recommendation Report")

                export_rows = []
                for item in recommendations:
                    export_rows.append({
                        "Role": item["Role"],
                        "Heuristic Skill Coverage (%)": item["Compatibility"],
                        "Required Skills Matched": ", ".join(item["Required Matched"]),
                        "Required Skills Not Identified": ", ".join(item["Required Missing"]),
                        "Preferred Skills Matched": ", ".join(item["Preferred Matched"]),
                        "Preferred Skills Not Identified": ", ".join(item["Preferred Missing"])
                    })

                report_df = pd.DataFrame(export_rows)
                st.download_button(
                    "Download Career Recommendations CSV",
                    data=report_df.to_csv(index=False),
                    file_name="career_recommendations.csv",
                    mime="text/csv"
                )

                st.info(
                    "Important: A skill not found in the resume text is treated as "
                    "'not identified', not proof that you do not possess that skill. "
                    "Add relevant experience or project evidence to your resume and "
                    "run the analysis again."
                )
            else:
                st.warning("No career recommendations could be generated from the current resume.")


# =====================================================
# 21. FOOTER
# =====================================================

st.divider()

st.caption(
    "Explainable AI Resume Intelligence | "
    "Python | NLP | Sentence Transformers | Streamlit"
)