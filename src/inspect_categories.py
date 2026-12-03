from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/internships_newgrad_10k.csv")
REPORT_DIR = Path("docs")


def print_value_counts(df: pd.DataFrame, column: str, top_n: int = 30) -> pd.DataFrame:
    print(f"\n[{column}]")
    if column not in df.columns:
        print("Column not found.")
        return pd.DataFrame()

    counts = (
        df[column]
        .fillna("<MISSING>")
        .astype(str)
        .value_counts()
        .rename_axis(column)
        .reset_index(name="count")
    )
    counts["percentage"] = (counts["count"] / len(df) * 100).round(2)

    print(counts.head(top_n).to_string(index=False))
    if len(counts) > top_n:
        print(f"... {len(counts) - top_n} more values")
    return counts


def main():
    print("=" * 65)
    print("InternLens - Job Category Inspection")
    print("=" * 65)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nTotal rows: {len(df):,}")

    # Inspect fields that can identify internship records and support filters.
    for column in ["job_type", "category", "work_type", "country", "state"]:
        counts = print_value_counts(df, column)
        if not counts.empty:
            counts.to_csv(
                REPORT_DIR / f"{column}_counts.csv",
                index=False,
                encoding="utf-8-sig"
            )

    # Show a few examples for each job_type so we can verify its meaning.
    if "job_type" in df.columns:
        print("\n[Example titles by job_type]")
        for job_type, group in df.groupby("job_type", dropna=False):
            print(f"\n--- {job_type} ({len(group):,} rows) ---")
            if "title" in group.columns:
                for title in group["title"].dropna().head(5):
                    print(f"- {title}")

    # Check description length and whether descriptions look like HTML.
    if "description" in df.columns:
        descriptions = df["description"].fillna("").astype(str)
        lengths = descriptions.str.len()
        html_rows = descriptions.str.contains(
            r"<[a-zA-Z][^>]*>", regex=True
        ).sum()

        print("\n[Description statistics]")
        print(f"Empty descriptions: {(lengths == 0).sum():,}")
        print(f"Average character length: {lengths.mean():.1f}")
        print(f"Median character length: {lengths.median():.1f}")
        print(f"HTML-like descriptions: {html_rows:,}")

    print("\nReports saved in docs/:")
    print("- job_type_counts.csv")
    print("- category_counts.csv")
    print("- work_type_counts.csv")
    print("- country_counts.csv")
    print("- state_counts.csv")
    print("\nInspection completed.")


if __name__ == "__main__":
    main()
