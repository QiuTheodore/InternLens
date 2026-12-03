import re
from typing import Dict, List


# Lightweight dictionary-based extraction. This is intentionally transparent
# and does not require a separately trained NLP model.
SKILL_PATTERNS = {
    "Python": r"\bpython\b",
    "Java": r"\bjava\b",
    "JavaScript": r"\bjavascript\b",
    "TypeScript": r"\btypescript\b",
    "C++": r"(?<!\w)c\+\+(?!\w)",
    "C#": r"(?<!\w)c#(?!\w)",
    "C": r"(?<!\w)c(?!\w)",
    "Go": r"\bgo(?:lang)?\b",
    "Rust": r"\brust\b",
    "Ruby": r"\bruby\b",
    "PHP": r"\bphp\b",
    "Swift": r"\bswift\b",
    "Kotlin": r"\bkotlin\b",
    "SQL": r"\bsql\b",
    "R": r"(?<!\w)r(?!\w)",
    "MATLAB": r"\bmatlab\b",
    "HTML": r"\bhtml5?\b",
    "CSS": r"\bcss3?\b",
    "React": r"\breact(?:\.js)?\b",
    "Angular": r"\bangular\b",
    "Vue": r"\bvue(?:\.js)?\b",
    "Node.js": r"\bnode(?:\.js)?\b",
    ".NET": r"\.net\b",
    "AWS": r"\baws\b|amazon web services",
    "Azure": r"\bazure\b",
    "Google Cloud": r"\bgoogle cloud\b|\bgcp\b",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "Linux": r"\blinux\b",
    "Git": r"\bgit(?:hub|lab)?\b",
    "Jenkins": r"\bjenkins\b",
    "Terraform": r"\bterraform\b",
    "Spark": r"\bapache spark\b|\bspark\b",
    "Hadoop": r"\bhadoop\b",
    "Machine Learning": r"\bmachine learning\b",
    "Deep Learning": r"\bdeep learning\b",
    "Natural Language Processing": r"\bnatural language processing\b|\bnlp\b",
    "PyTorch": r"\bpytorch\b",
    "TensorFlow": r"\btensorflow\b",
    "Pandas": r"\bpandas\b",
    "NumPy": r"\bnumpy\b",
    "Scikit-learn": r"\bscikit[- ]learn\b|\bsklearn\b",
    "Tableau": r"\btableau\b",
    "Power BI": r"\bpower bi\b",
    "Excel": r"\bexcel\b|microsoft excel",
    "Figma": r"\bfigma\b",
    "Jira": r"\bjira\b",
    "Agile": r"\bagile\b",
    "REST APIs": r"\brest(?:ful)? apis?\b",
    "GraphQL": r"\bgraphql\b",
    "MongoDB": r"\bmongodb\b",
    "PostgreSQL": r"\bpostgres(?:ql)?\b",
    "MySQL": r"\bmysql\b",
    "Redis": r"\bredis\b",
    "C++": r"(?<!\w)c\+\+(?!\w)",
}

QUALIFICATION_PATTERNS = [
    ("PhD / Doctorate", r"\bph\.?\s*d\.?\b|\bdoctorate\b|doctoral"),
    ("Master's degree", r"\bmaster'?s\b|\bm\.?\s*s\.?\b|\bgraduate degree\b"),
    ("Bachelor's degree", r"\bbachelor'?s\b|\bb\.?\s*s\.?\b|\bundergraduate degree\b"),
    ("Associate degree", r"\bassociate'?s degree\b"),
    ("Currently enrolled student", r"\bcurrently enrolled\b|\benrolled in\b|\bstudent currently pursuing\b"),
    ("Graduate student", r"\bgraduate student\b|\bgraduate students\b"),
    ("Undergraduate student", r"\bundergraduate student\b|\bundergraduate students\b"),
    ("Relevant field of study", r"\bdegree in\b|\bmajor in\b|\bstudying\b"),
]


def _text(value) -> str:
    if value is None:
        return ""
    return str(value)


def extract_skills(text: str) -> List[str]:
    """Return skills found in text, in the order defined by the dictionary."""
    content = _text(text).lower()
    found = []
    for skill, pattern in SKILL_PATTERNS.items():
        if re.search(pattern, content, flags=re.IGNORECASE):
            if skill not in found:
                found.append(skill)
    return found


def extract_qualifications(text: str) -> List[str]:
    """Extract common education/student requirements using transparent rules."""
    content = _text(text).lower()
    found = []
    for label, pattern in QUALIFICATION_PATTERNS:
        if re.search(pattern, content, flags=re.IGNORECASE):
            found.append(label)
    return found


def extract_job_info(job: Dict, query: str = "", method: str = "") -> Dict:
    """Extract job attributes and create a conservative match explanation."""
    title = _text(job.get("title"))
    description = _text(job.get("description_clean") or job.get("description"))
    category = _text(job.get("category"))
    searchable = " ".join([title, category, description])

    job_skills = extract_skills(searchable)
    query_skills = extract_skills(query)
    matched_skills = [skill for skill in query_skills if skill in job_skills]
    qualifications = extract_qualifications(description)

    reasons = []
    if matched_skills:
        reasons.append("Matching skills: " + ", ".join(matched_skills))

    query_lower = _text(query).lower()
    location = _text(job.get("location"))
    if location and any(token in query_lower for token in location.lower().split() if len(token) > 2):
        reasons.append(f"Location matches the query: {location}")

    if not reasons:
        if method == "Sentence-BERT":
            reasons.append("Ranked by semantic similarity between the query and job description.")
        elif method == "BM25":
            reasons.append("Ranked by keyword relevance between the query and job description.")
        else:
            reasons.append("Returned by the selected retrieval method.")

    return {
        "skills": job_skills,
        "qualifications": qualifications,
        "matched_skills": matched_skills,
        "explanation": " ".join(reasons),
    }
