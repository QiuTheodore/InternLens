from pathlib import Path
import pandas as pd


DATA_PATH = Path("data/processed/jobs_clean.csv")
OUTPUT_DIR = Path("docs")
OUTPUT_PATH = OUTPUT_DIR / "jobs_without_intern_in_title.csv"


def main():
    print("=" * 65)
    print("InternLens - Review Internship Title Anomalies")
    print("=" * 65)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH.resolve()}\n"
            "Run src/preprocess_data.py first."
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Non-capturing group avoids the pandas warning from the earlier script.
    title_has_intern = df["title"].fillna("").astype(str).str.contains(
        r"\b(?:intern|internship)\b",
        case=False,
        regex=True,
        na=False
    )

    suspicious = df.loc[~title_has_intern].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Export fields useful for manual review. Keep the complete cleaned
    # description so the records can be judged from their actual content.
    columns = [
        "title", "company", "location", "country", "category",
        "job_type", "description_clean", "apply_url"
    ]
    columns = [column for column in columns if column in suspicious.columns]
    suspicious[columns].to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nProcessed internship rows: {len(df):,}")
    print(f"Titles containing 'intern'/'internship': {int(title_has_intern.sum()):,}")
    print(f"Titles without those words: {len(suspicious):,}")
    print("\nFirst 40 titles for manual review:")

    for number, title in enumerate(suspicious["title"].head(40), start=1):
        print(f"{number:2}. {title}")

    print("\nPotentially misclassified records saved to:")
    print(OUTPUT_PATH)
    print(
        "\nReview this CSV before deciding whether to exclude these rows. "
        "A title without 'intern' is a warning signal, not proof that the "
        "posting is not an internship."
    )


if __name__ == "__main__":
    main()
