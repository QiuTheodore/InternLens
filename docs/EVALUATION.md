# Retrieval Evaluation

## Setup

The collection contains 6,146 cleaned records labeled Internship by the source dataset. Both retrieval methods were run on 25 queries, returning ten ranked results per query per method (500 ranked results). Deduplication within each query produced 456 distinct query–job pairs. The reviewer used binary relevance judgments with retrieval method, rank and score hidden.

## Coverage

- Manually judged pairs: 169 / 456.
- Fully judged queries: 9 / 25.
- Queries included in relevance metrics: Q01, Q02, Q03, Q04, Q05, Q06, Q07, Q08, Q09
- Response time: all collected queries, one measurement per query per method.

Only queries with every pooled candidate judged contribute to both methods' relevance scores. Unjudged candidates are not treated as nonrelevant. The same complete-query subset is used for both methods.

## Results

| Method | Judged queries | Precision@10 | MRR@10 | Mean response time (ms) |
|---|---:|---:|---:|---:|
| BM25 | 9 | 0.8111 | 0.8556 | 19.658 |
| Sentence-BERT | 9 | 0.7889 | 0.8333 | 12.804 |

Precision@10 counts relevant results divided by ten. MRR@10 averages the reciprocal rank of the first relevant result among the top ten, or zero if none is relevant. Timing excludes model/index initialization and is specific to the local environment and this workload.

## Interpretation and limitations

- Precision@10: BM25 was higher by 0.0222 on the fully judged subset.
- MRR@10: BM25 was higher by 0.0222 on the fully judged subset.
- Mean warm-query response time: Sentence-BERT was lower by 6.855 ms.
- The original proposal planned relevance judgments across about 25 queries. Only the completed subset was evaluated for relevance; these preliminary results may be affected by query-selection bias and should not be generalized to all 25 queries.
- Judgments are subjective and based on the available posting text; the source contains some misclassified or truncated postings. The corpus is a historical snapshot, not a live vacancy database.
- The top-ten pool cannot establish recall over the full collection. Timing was measured once per query and is not a hardware-independent benchmark.
- BM25 matches words; Sentence-BERT compares dense vectors and may miss important constraints such as exact locations or skills. Long inputs may be truncated by the pretrained model.

## Reproducibility

See `evaluation/queries.json`, `query_times.csv`, `pooled_labels.csv`, `ranked_results.csv`, `query_coverage.csv`, `per_query_metrics.csv`, and `metrics.csv`. Blank relevance values indicate unjudged pairs. Run `python evaluation/evaluate.py score` locally with the original dataset and collected run files to regenerate this report. The public repository need not redistribute the source postings.
