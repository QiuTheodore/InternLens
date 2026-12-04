# InternLens

**InternLens: Intelligent Internship Search and Job Posting Analysis System**

A small information retrieval demo that searches internship postings with BM25 and Sentence-BERT, extracts common skills and education requirements, and presents results through Streamlit.

## Features

- Search 6,146 cleaned internship postings.
- Switch between BM25 keyword retrieval and Sentence-BERT semantic retrieval.
- Filter by category, location, and work type.
- Extract common technical skills and education/student requirements using transparent rules.
- View ranked results, matching explanations, and application links.
- Compare both methods on 25 timed queries and compute Precision@10 and MRR@10 on fully judged query pools.

## Requirements

- Python 3.13 (tested on Windows; other versions may work)
- Windows, macOS, or Linux
- Internet connection for the first Sentence-BERT model download

## Setup (Windows PowerShell)

Run commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run this in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Download the historical dataset from its [source repository](https://github.com/arham766/internships-2026). Review the source usage terms before downloading or redistributing. From PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path data/raw
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/arham766/internships-2026/master/internships_newgrad_10k.csv" -OutFile "data/raw/internships_newgrad_10k.csv"
```

The raw dataset should be placed at:

```text
data/raw/internships_newgrad_10k.csv
```

Create the processed dataset:

```powershell
python src/preprocess_data.py
```

The preprocessing script creates:

```text
data/processed/jobs_clean.csv
```

## Run the application

```powershell
python -m streamlit run app.py
```

Choose BM25 or Sentence-BERT in the sidebar, enter a natural-language query, and optionally filter by category, location, or work type.

The first Sentence-BERT search downloads `all-MiniLM-L6-v2` and builds a local embedding cache. Later searches reuse that cache.

## Evaluate retrieval

Generate top-10 results for the 25 evaluation queries using both methods:

```powershell
python evaluation/evaluate.py collect
```

This creates:
- `evaluation/relevance_judgments_template.csv`
- `evaluation/query_times.csv`

Run the blind pooled relevance review interface:

```powershell
streamlit run evaluation/review_relevance.py --server.port 8502
```

Judge whether each posting satisfies the query. Each binary judgment is saved immediately to `evaluation/pooled_labels.csv`. You may stop and resume without losing saved labels. Do not recollect results or change the dataset while labels exist.

To score the existing run (including partially completed annotation):

```powershell
python evaluation/evaluate.py score
```

The scoring script uses only fully judged query pools for Precision@10 and MRR@10. All timed queries contribute to response time. Missing labels are not counted as nonrelevant. It produces `evaluation/metrics.csv`, `query_coverage.csv`, `per_query_metrics.csv`, `ranked_results.csv`, and `docs/EVALUATION.md`.

The generated [evaluation report](docs/EVALUATION.md) describes the actual experiment coverage and limitations. Raw and processed postings and local model caches are excluded from the public repository.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Project structure

```text
InternLens/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── preprocess_data.py
│   ├── retriever.py
│   └── extractor.py
├── evaluation/
│   ├── queries.json
│   └── evaluate.py
├── tests/
│   └── test_system.py
├── app.py
├── requirements.txt
└── README.md
```

## Data source

The raw dataset is obtained from the `arham766/internships-2026` GitHub repository. Review the source repository's terms and usage conditions before redistributing the raw data.

## Project Presentation and Software Tutorial

- [Presentation Slides (PowerPoint)](docs/InternLens_CS410_Presentation.pptx)
- [Software Usage Tutorial (Illinois Media Space)](https://mediaspace.illinois.edu/media/t/1_we74fn4o)

The presentation covers project motivation, objectives, technical approaches, experimental results, and a live demonstration of InternLens.
