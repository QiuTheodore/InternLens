from html.parser import HTMLParser
from pathlib import Path
import html
import re

import pandas as pd


RAW_PATH = Path("data/raw/internships_newgrad_10k.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_PATH = OUTPUT_DIR / "jobs_clean.csv"
REPORT_PATH = OUTPUT_DIR / "preprocessing_report.txt"


class HTMLTextExtractor(HTMLParser):
    """Convert HTML descriptions into readable plain text."""

    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3",
        "h4", "h5", "h6", "tr", "td", "th", "section", "article"
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip_depth += 1
        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)

    def get_text(self):
        return " ".join(self.parts)


def clean_html(value) -> str:
    if pd.isna(value):
        return ""

    parser = HTMLTextExtractor()
    try:
        parser.feed(str(value))
        text = parser.get_text()
    except Exception:
        # Fallback for malformed HTML.
        text = re.sub(r"<[^>]*>", " ", str(value))

    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    print("=" * 65)
    print("InternLens - Data Preprocessing")
    print("=" * 65)

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_PATH.resolve()}"
        )

    df = pd.read_csv(RAW_PATH, low_memory=False)
    raw_count = len(df)

    required_columns = {
        "title", "company", "location", "job_type",
        "category", "description", "apply_url"
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    # The proposal focuses on internship postings, so retain the
    # records explicitly labeled as Internship in the source dataset.
    job_type_normalized = (
        df["job_type"].fillna("").astype(str).str.strip().str.casefold()
    )
    jobs = df.loc[job_type_normalized.eq("internship")].copy()
    internship_count = len(jobs)

    # Remove records without a usable job description.
    jobs["description"] = jobs["description"].fillna("").astype(str)
    jobs = jobs.loc[jobs["description"].str.strip().ne("")].copy()
    removed_empty_descriptions = internship_count - len(jobs)

    # Clean HTML from descriptions.
    jobs["description_clean"] = jobs["description"].map(clean_html)

    # Remove descriptions that become empty after HTML cleaning.
    before_clean_empty_removal = len(jobs)
    jobs = jobs.loc[jobs["description_clean"].str.strip().ne("")].copy()
    removed_after_cleaning = before_clean_empty_removal - len(jobs)

    # Create one searchable text field for both retrieval methods.
    # Keep the original columns as well for display and filtering.
    text_columns = ["title", "category", "company", "location", "description_clean"]
    for column in text_columns:
        jobs[column] = jobs[column].fillna("").astype(str).str.strip()

    jobs["search_text"] = jobs[text_columns].agg(" ".join, axis=1)
    jobs["search_text"] = (
        jobs["search_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    )

    # Diagnostic only: do not automatically discard records whose title
    # does not contain "intern"; their descriptions may still be internships.
    title_has_intern = jobs["title"].str.contains(
        r"\bintern(ship)?\b", case=False, regex=True, na=False
    )
    title_without_intern_count = int((~title_has_intern).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    report_lines = [
        "InternLens preprocessing report",
        "=" * 40,
        f"Raw dataset rows: {raw_count:,}",
        f"Rows labeled Internship: {internship_count:,}",
        f"Removed missing descriptions: {removed_empty_descriptions:,}",
        f"Removed empty descriptions after HTML cleaning: {removed_after_cleaning:,}",
        f"Final processed rows: {len(jobs):,}",
        f"Titles without 'intern' wording (diagnostic only): {title_without_intern_count:,}",
        "",
        "Final columns:",
        ", ".join(jobs.columns),
        "",
        f"Output: {OUTPUT_PATH}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n[Preprocessing summary]")
    for line in report_lines[2:8]:
        print(line)

    print("\n[Sample cleaned descriptions]")
    for _, row in jobs[["title", "description_clean"]].head(3).iterrows():
        print(f"\nTitle: {row['title']}")
        print(f"Description: {row['description_clean'][:350]}...")

    print("\n[Saved files]")
    print(f"- {OUTPUT_PATH}")
    print(f"- {REPORT_PATH}")
    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
