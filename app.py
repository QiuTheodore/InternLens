from pathlib import Path

import streamlit as st

from src.extractor import extract_job_info
from src.retriever import InternshipSearchEngine


st.set_page_config(
    page_title="InternLens",
    page_icon="🔎",
    layout="wide",
)

DATA_PATH = Path("data/processed/jobs_clean.csv")


@st.cache_resource(show_spinner="Loading internship search engine...")
def load_engine(data_path: str):
    return InternshipSearchEngine(data_path=data_path)


def safe_text(value, fallback="Not specified"):
    value = str(value).strip() if value is not None else ""
    return value if value and value.lower() != "nan" else fallback


st.title("🔎 InternLens")
st.caption("Intelligent Internship Search and Job Posting Analysis System")
st.write(
    "Search internship opportunities using keyword-based BM25 or "
    "semantic Sentence-BERT retrieval."
)

if not DATA_PATH.exists():
    st.error(
        "Processed dataset not found. First run "
        "`python src/preprocess_data.py` from the project root."
    )
    st.stop()

try:
    engine = load_engine(str(DATA_PATH))
except Exception as exc:
    st.exception(exc)
    st.stop()

st.sidebar.header("Search Settings")
method = st.sidebar.radio(
    "Retrieval method",
    ["BM25", "Sentence-BERT"],
    help="BM25 matches query terms; Sentence-BERT compares semantic meaning.",
)
top_k = st.sidebar.selectbox("Number of results", [5, 10, 20], index=1)

def options_for(column):
    if column not in engine.df.columns:
        return ["All"]
    values = sorted(
        value for value in engine.df[column].astype(str).unique()
        if value and value.lower() != "nan"
    )
    return ["All"] + values

categories = options_for("category")
locations = options_for("location")
work_types = options_for("work_type")

selected_category = st.sidebar.selectbox("Category", categories)
selected_location = st.sidebar.selectbox("Location", locations)
selected_work_type = st.sidebar.selectbox("Work type", work_types)

with st.form("internship_search_form"):
    query = st.text_input(
        "What kind of internship are you looking for?",
        placeholder="e.g. Python backend internships for graduate students",
    )
    submitted = st.form_submit_button("Search internships", type="primary")

if submitted:
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        filters = {
            "category": selected_category,
            "location": selected_location,
            "work_type": selected_work_type,
        }
        try:
            with st.spinner(f"Searching with {method}..."):
                results, elapsed_ms = engine.search(
                    query=query,
                    method=method,
                    top_k=top_k,
                    filters=filters,
                )
            st.session_state["last_results"] = results
            st.session_state["last_query"] = query
            st.session_state["last_method"] = method
            st.session_state["last_elapsed_ms"] = elapsed_ms
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            if method == "Sentence-BERT":
                st.info(
                    "The first semantic search downloads the pretrained "
                    "all-MiniLM-L6-v2 model. Check your internet connection "
                    "and try again."
                )

if "last_results" in st.session_state:
    results = st.session_state["last_results"]
    st.divider()
    st.subheader("Search Results")
    st.caption(
        f"Query: {st.session_state['last_query']} · "
        f"Method: {st.session_state['last_method']}"
    )

    metric1, metric2 = st.columns(2)
    metric1.metric("Jobs found", len(results))
    metric2.metric(
        "Query time",
        f"{st.session_state['last_elapsed_ms']:.1f} ms",
    )

    if results.empty:
        st.info("No jobs matched the selected filters. Try broader filters.")
    else:
        for _, job in results.iterrows():
            info = extract_job_info(
                job.to_dict(),
                query=st.session_state["last_query"],
                method=st.session_state["last_method"],
            )
            with st.container(border=True):
                left, right = st.columns([5, 1])
                with left:
                    st.markdown(f"### {safe_text(job.get('title'))}")
                    st.write(
                        f"**{safe_text(job.get('company'))}** · "
                        f"{safe_text(job.get('location'))}"
                    )
                with right:
                    st.metric("Rank", int(job.get("rank", 0)))
                    st.caption(f"Score: {float(job.get('score', 0)):.4f}")

                tags = []
                for skill in info["skills"][:12]:
                    tags.append(skill)
                if tags:
                    st.markdown("**Detected skills:** " + " · ".join(tags))
                else:
                    st.caption("No skills from the current extraction dictionary were detected.")

                st.write("**Why this result matched:** " + info["explanation"])

                if info["qualifications"]:
                    st.write(
                        "**Education / qualifications detected:** "
                        + ", ".join(info["qualifications"])
                    )

                apply_url = safe_text(job.get("apply_url"), "")
                if apply_url.startswith(("https://", "http://")):
                    st.markdown(f"[View application page]({apply_url})")

                description = safe_text(
                    job.get("description_clean") or job.get("description"),
                    "",
                )
                with st.expander("View job description"):
                    st.write(description[:12000] if description else "No description available.")

st.sidebar.divider()
st.sidebar.caption(f"Dataset: {len(engine.df):,} cleaned internship postings")
st.sidebar.caption("Data source: internships-2026 GitHub dataset")
