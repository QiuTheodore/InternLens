import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



QUERIES_PATH = PROJECT_ROOT / "evaluation/queries.json"
TEMPLATE_PATH = PROJECT_ROOT / "evaluation/relevance_judgments_template.csv"
JUDGMENTS_PATH = PROJECT_ROOT / "evaluation/relevance_judgments.csv"
TIMES_PATH = PROJECT_ROOT / "evaluation/query_times.csv"
METRICS_PATH = PROJECT_ROOT / "evaluation/metrics.csv"
DATA_PATH = PROJECT_ROOT / "data/processed/jobs_clean.csv"


def collect():
    from src.retriever import InternshipSearchEngine
    if (PROJECT_ROOT / "evaluation/pooled_labels.csv").exists():
        raise RuntimeError("Existing human labels found. Back up the entire evaluation directory before collecting a new run. Use score for the existing run.")
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    engine = InternshipSearchEngine(DATA_PATH)

    print("Warming up retrieval methods before timing...")
    engine.warm_up("BM25")
    engine.search("software engineering internship", "BM25", 10)
    engine.warm_up("Sentence-BERT")
    engine.search("software engineering internship", "Sentence-BERT", 10)

    judgment_rows = []
    timing_rows = []

    for query_item in queries:
        qid = query_item["query_id"]
        query = query_item["query"]
        print(f"\n{qid}: {query}")

        for method in ["BM25", "Sentence-BERT"]:
            results, elapsed_ms = engine.search(query, method, top_k=10)
            timing_rows.append({
                "query_id": qid,
                "query": query,
                "method": method,
                "response_time_ms": round(elapsed_ms, 3),
            })

            for _, row in results.iterrows():
                judgment_rows.append({
                    "query_id": qid,
                    "query": query,
                    "method": method,
                    "rank": int(row["rank"]),
                    "job_id": str(row["job_id"]),
                    "title": row.get("title", ""),
                    "company": row.get("company", ""),
                    "location": row.get("location", ""),
                    "apply_url": row.get("apply_url", ""),
                    "score": float(row["score"]),
                    "relevant": "",
                })

            print(f"  {method}: {len(results)} results, {elapsed_ms:.2f} ms")

    pd.DataFrame(judgment_rows).to_csv(
        TEMPLATE_PATH, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(timing_rows).to_csv(
        TIMES_PATH, index=False, encoding="utf-8-sig"
    )

    print("\nCollection completed.")
    print(f"Relevance template: {TEMPLATE_PATH}")
    print(f"Query timings: {TIMES_PATH}")
    print(
        "\nNext: streamlit run evaluation/review_relevance.py --server.port 8502"
    )


METHODS = ['BM25', 'Sentence-BERT']


def score():
    from review_relevance import load_pool, signature, read_labels, LABELS
    runs, pool = load_pool(TEMPLATE_PATH, DATA_PATH)
    fp = signature(runs, pool)
    labels = read_labels(LABELS, fp)
    keys = set(zip(pool.query_id, pool.job_id))
    if not set(labels).issubset(keys):
        raise ValueError('Saved labels do not match the retrieved pool.')
    queries = json.loads(QUERIES_PATH.read_text(encoding='utf-8'))
    expected = {str(q['query_id']): q['query'] for q in queries}
    if len(expected) != len(queries) or set(runs.query_id) != set(expected):
        raise ValueError('Query IDs do not match the configured queries.')
    if not runs['query'].eq(runs.query_id.map(expected)).all():
        raise ValueError('Query texts do not match the configured queries.')
    if set(runs.method) != set(METHODS):
        raise ValueError('Unexpected retrieval methods.')
    runs['rank'] = pd.to_numeric(runs['rank'], errors='raise')
    for qid in expected:
        for method in METHODS:
            group = runs[(runs.query_id == qid) & (runs.method == method)]
            if sorted(group['rank'].tolist()) != list(range(1, 11)) or group.job_id.duplicated().any():
                raise ValueError(f'Expected ten distinct ranked results: {qid}, {method}.')
    coverage = []
    detail = []
    complete = []
    for qid, q in expected.items():
        qkeys = {k for k in keys if k[0] == qid}
        done = len(qkeys & labels.keys())
        finished = done == len(qkeys)
        coverage.append(dict(query_id=qid, query=q, labeled=done, total=len(qkeys), complete=finished))
        if not finished:
            continue
        complete.append(qid)
        for method in METHODS:
            group = runs[(runs.query_id == qid) & (runs.method == method)].sort_values('rank')
            rel = [labels[(qid, j)] for j in group.job_id]
            detail.append(dict(query_id=qid, method=method, precision_at_10=sum(rel)/10,
                               reciprocal_rank_at_10=next((1/i for i,v in enumerate(rel,1) if v),0.0)))
    times = pd.read_csv(TIMES_PATH, dtype={'query_id': str})
    expected_pairs = {(q,m) for q in expected for m in METHODS}
    if set(zip(times.query_id,times.method)) != expected_pairs or len(times) != len(expected_pairs):
        raise ValueError('Timing data do not contain exactly one measurement per query/method.')
    if not times['query'].eq(times.query_id.map(expected)).all():
        raise ValueError('Timing query texts do not match.')
    times['response_time_ms'] = pd.to_numeric(times['response_time_ms'],errors='raise')
    import math
    if not times.response_time_ms.map(lambda x: math.isfinite(x) and x >= 0).all():
        raise ValueError('Invalid timing values.')
    detail_df = pd.DataFrame(detail, columns=['query_id','method','precision_at_10','reciprocal_rank_at_10'])
    metrics = []
    for method in METHODS:
        subset = detail_df[detail_df.method == method]
        metrics.append(dict(method=method, queries_evaluated=len(complete),
                            precision_at_10=subset.precision_at_10.mean() if len(subset) else None,
                            mrr_at_10=subset.reciprocal_rank_at_10.mean() if len(subset) else None,
                            timing_queries=len(expected),
                            average_response_time_ms=times.loc[times.method == method,'response_time_ms'].mean()))
    results = pd.DataFrame(metrics)
    pd.DataFrame(coverage).to_csv(PROJECT_ROOT/'evaluation/query_coverage.csv',index=False)
    detail_df.to_csv(PROJECT_ROOT/'evaluation/per_query_metrics.csv',index=False)
    results.to_csv(METRICS_PATH,index=False)
    # Minimal audit files: IDs, ranks, scores, labels only; no job descriptions or titles.
    audit = runs[['query_id','method','rank','job_id','score']].copy()
    audit['relevant'] = [labels.get((q,j)) for q,j in zip(audit.query_id,audit.job_id)]
    audit.to_csv(PROJECT_ROOT/'evaluation/ranked_results.csv',index=False)
    print(f'Pooled labels: {len(labels)}/{len(keys)}')
    print(f'Fully labeled queries: {len(complete)}/{len(expected)}')
    print(pd.DataFrame(coverage)[['query_id','labeled','total','complete']].to_string(index=False))
    print('\nMetrics:')
    print(results.to_string(index=False))
    report = ['# Retrieval Evaluation','',
        '## Setup','',
        f'The collection contains {pd.read_csv(DATA_PATH, usecols=["title"]).shape[0]:,} cleaned records labeled Internship by the source dataset. Both retrieval methods were run on {len(expected)} queries, returning ten ranked results per query per method ({len(runs)} ranked results). Deduplication within each query produced {len(keys)} distinct query–job pairs. The reviewer used binary relevance judgments with retrieval method, rank and score hidden.', '',
        '## Coverage','',
        f'- Manually judged pairs: {len(labels)} / {len(keys)}.',
        f'- Fully judged queries: {len(complete)} / {len(expected)}.',
        '- Queries included in relevance metrics: ' + (', '.join(complete) or 'None.'),
        '- Response time: all collected queries, one measurement per query per method.', '',
        'Only queries with every pooled candidate judged contribute to both methods\' relevance scores. Unjudged candidates are not treated as nonrelevant. The same complete-query subset is used for both methods.', '',
        '## Results','',
        '| Method | Judged queries | Precision@10 | MRR@10 | Mean response time (ms) |',
        '|---|---:|---:|---:|---:|']
    def fmt(v): return 'Not measured' if v is None else f'{v:.4f}'
    for m in metrics:
        report.append(f"| {m['method']} | {len(complete)} | {fmt(m['precision_at_10'])} | {fmt(m['mrr_at_10'])} | {m['average_response_time_ms']:.3f} |")
    report += ['', 'Precision@10 counts relevant results divided by ten. MRR@10 averages the reciprocal rank of the first relevant result among the top ten, or zero if none is relevant. Timing excludes model/index initialization and is specific to the local environment and this workload.', '', '## Interpretation and limitations','']
    b,s = metrics
    for field,name in [('precision_at_10','Precision@10'),('mrr_at_10','MRR@10')]:
        if complete:
            diff = s[field]-b[field]
            report.append(f'- {name}: ' + ('Both methods tied.' if abs(diff)<1e-12 else f'{s["method"] if diff>0 else b["method"]} was higher by {abs(diff):.4f} on the fully judged subset.'))
    diff=b['average_response_time_ms']-s['average_response_time_ms']
    report.append(f'- Mean warm-query response time: {s["method"] if diff>0 else b["method"]} was lower by {abs(diff):.3f} ms.' if abs(diff)>1e-12 else '- Mean warm-query response times were equal.')
    if not complete:
        report.append('- No query has a fully judged pool yet; retrieval effectiveness cannot be estimated from these labels.')
    elif len(complete)<len(expected):
        report.append('- The original proposal planned relevance judgments across about 25 queries. Only the completed subset was evaluated for relevance; these preliminary results may be affected by query-selection bias and should not be generalized to all 25 queries.')
    report += ['- Judgments are subjective and based on the available posting text; the source contains some misclassified or truncated postings. The corpus is a historical snapshot, not a live vacancy database.', '- The top-ten pool cannot establish recall over the full collection. Timing was measured once per query and is not a hardware-independent benchmark.', '- BM25 matches words; Sentence-BERT compares dense vectors and may miss important constraints such as exact locations or skills. Long inputs may be truncated by the pretrained model.', '', '## Reproducibility','', 'See `evaluation/queries.json`, `query_times.csv`, `pooled_labels.csv`, `ranked_results.csv`, `query_coverage.csv`, `per_query_metrics.csv`, and `metrics.csv`. Blank relevance values indicate unjudged pairs. Run `python evaluation/evaluate.py score` locally with the original dataset and collected run files to regenerate this report. The public repository need not redistribute the source postings.','']
    (PROJECT_ROOT/'docs').mkdir(exist_ok=True)
    (PROJECT_ROOT/'docs/EVALUATION.md').write_text('\n'.join(report),encoding='utf-8')
    print('\nSaved metrics, coverage, ranked results, and docs/EVALUATION.md.')
    if not complete:
        print('No fully labeled query yet. Finish one or more queries before reporting relevance metrics.')


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in {'collect','score'}:
        raise SystemExit('Usage: python evaluation/evaluate.py [collect|score]')
    {'collect':collect,'score':score}[sys.argv[1]]()
