# InternLens Implementation

## 1. System overview

InternLens is a lightweight internship information retrieval application. The system loads a cleaned CSV collection, builds a BM25 index, optionally builds Sentence-BERT embeddings, extracts job attributes with transparent text rules, and displays ranked results through Streamlit.

## 2. Data processing

The preprocessing stage retains rows whose source `job_type` is `Internship`, removes records with empty descriptions, converts HTML descriptions into plain text, and creates a combined `search_text` field from title, category, company, location, and cleaned description.

The source classification is retained as the inclusion criterion. A title without the word "intern" is not automatically discarded because co-op and other internship titles may use different wording.

## 3. BM25 retrieval

The BM25 method tokenizes each job's combined search text and builds an Okapi BM25 index with `rank-bm25`. At query time, it tokenizes the query, scores the collection, applies optional structured filters, and returns the highest-scoring jobs.

## 4. Sentence-BERT retrieval

The semantic method uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` model. It encodes each job's combined search text into a dense vector and normalizes the embeddings. The query is encoded in the same vector space, and cosine similarity is computed using the dot product of normalized vectors.

Corpus embeddings are cached locally with a dataset/model fingerprint so they can be reused on later runs.

## 5. Attribute extraction

A small skill dictionary and regular expressions detect common programming languages, frameworks, cloud platforms, data tools, and education/student requirements. This rule-based approach is intentionally simple and explainable; it is not a comprehensive resume/job entity extraction model.

## 6. User interface

The Streamlit application provides:
- Natural-language query input
- BM25 / Sentence-BERT selection
- Category, location, and work-type filters
- Ranked job results and scores
- Detected skills and education requirements
- A short matching explanation
- Original application links and job descriptions

## 7. Evaluation

The evaluation script collects the top ten results from both retrieval methods for 25 predefined queries. The review tool deduplicates candidates by query and job ID, hides the retrieval method, rank and score, and saves binary judgments immediately. The scoring script validates the run against the dataset and saved-label fingerprint. Only completely judged pools are used for paired relevance comparisons; all collected queries are used for latency. Precision@10 counts relevant results divided by ten. MRR@10 averages the reciprocal rank of the first relevant result within the top ten, or zero if none is relevant. Warm-query timing excludes model download and corpus index construction.

## 8. Limitations

The source classification includes mislabeled jobs (for example, titles containing "Internal" or "Internet"). The inclusion rule retains the source Internship category for reproducibility; the data are not verified live openings. Some descriptions are truncated or lack qualification and work-type details. Location is primarily taken from source metadata rather than inferred from free text. Skill and qualification detection uses a limited dictionary and can produce false matches or miss synonyms. Matching explanations identify detected skills or the selected retrieval method, not a causal attribution of neural scores. The pretrained semantic encoder may truncate lengthy job descriptions. The application uses local CSV and in-memory scoring rather than a production-scale indexing service.

See `EVALUATION.md` for measured results and actual judgment coverage.
