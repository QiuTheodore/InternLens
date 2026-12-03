"""Blind pooled relevance assessment for InternLens. Run with Streamlit."""
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'evaluation'
TEMPLATE = EVAL / 'relevance_judgments_template.csv'
DATA = ROOT / 'data/processed/jobs_clean.csv'
LABELS = EVAL / 'pooled_labels.csv'
OUTPUT = EVAL / 'relevance_judgments.csv'
KEY = ['query_id', 'job_id']


def load_pool(template, data):
    runs = pd.read_csv(template, dtype=str, keep_default_na=False)
    jobs = pd.read_csv(data, low_memory=False).fillna('').reset_index(drop=True)
    jobs['job_id'] = jobs.index.astype(str)
    for c in KEY + ['query', 'method', 'rank', 'title']:
        if c not in runs:
            raise ValueError(f'Missing run column: {c}')
    # Verify that the dataset still corresponds to the collected results.
    check = runs[['job_id', 'title']].merge(jobs[['job_id', 'title']], on='job_id', how='left', suffixes=('_run', '_data'), validate='many_to_one')
    if not check['title_run'].eq(check['title_data']).all():
        raise ValueError('Dataset changed since collection. Re-run evaluate.py collect before labeling.')
    pool = runs[['query_id', 'query', 'job_id']].drop_duplicates(KEY)
    fields = ['job_id', 'title', 'company', 'location', 'country', 'work_type', 'category', 'description_clean']
    pool = pool.merge(jobs[[c for c in fields if c in jobs]], on='job_id', validate='many_to_one')
    # Shuffle within each query so BM25/SBERT order is hidden from the reviewer.
    pool = pool.sample(frac=1, random_state=410).sort_values('query_id', kind='stable').reset_index(drop=True)
    return runs, pool


def signature(runs, pool):
    h = hashlib.sha256()
    for frame in (runs.drop(columns=['relevant'], errors='ignore'), pool):
        h.update(frame.to_csv(index=False).encode('utf-8'))
    return h.hexdigest()


def read_labels(path, fingerprint):
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(df) and not df['fingerprint'].eq(fingerprint).all():
        raise ValueError('Existing labels belong to a different run. Back up or rename pooled_labels.csv before proceeding.')
    if df.duplicated(KEY).any() or not df['relevant'].isin(['0','1']).all():
        raise ValueError('Invalid saved labels.')
    return {(r.query_id, r.job_id): int(r.relevant) for r in df.itertuples()}


def write_labels(path, labels, fingerprint):
    rows = [{'query_id': q, 'job_id': j, 'relevant': v, 'fingerprint': fingerprint} for (q,j),v in sorted(labels.items())]
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows, columns=KEY + ['relevant', 'fingerprint']).to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def export_judgments(runs, labels, path):
    out = runs.copy()
    out['relevant'] = [labels.get((q,j)) for q,j in zip(out['query_id'],out['job_id'])]
    if out['relevant'].isna().any():
        raise ValueError('Finish all pooled relevance labels before exporting.')
    out['relevant'] = out['relevant'].astype(int)
    tmp = path.with_suffix('.tmp')
    out.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def main():
    import streamlit as st
    st.set_page_config(page_title='InternLens Relevance Review', layout='wide')
    st.title('InternLens | Relevance Review')
    st.caption('Blind, pooled human relevance assessment. Retrieval methods, ranks and scores are hidden.')

    @st.cache_data
    def cached_pool(template_mtime, data_mtime):
        return load_pool(TEMPLATE, DATA)

    try:
        runs, pool = cached_pool(TEMPLATE.stat().st_mtime_ns, DATA.stat().st_mtime_ns)
        fp = signature(runs, pool)
        labels = read_labels(LABELS, fp)
    except Exception as e:
        st.error(str(e))
        st.stop()
    keys = list(zip(pool['query_id'], pool['job_id']))
    valid_keys = set(keys)
    if not set(labels).issubset(valid_keys):
        st.error('Saved labels include jobs outside the current pool.')
        st.stop()
    done = len(labels)
    total = len(keys)
    if not total:
        st.error('No collected search results found.')
        st.stop()
    st.progress(done / total, text=f'{done} / {total} unique query-job pairs reviewed')
    st.caption(f'{len(runs)} original ranked results; {len(runs)-total} duplicate query-job pairs removed.')
    st.info('Label Relevant (1) if the posting is a genuine internship/co-op and meets the main requirements in the query. Label Not relevant (0) for wrong role, clearly incompatible location or qualification, non-internship, or insufficient evidence of the essential requested criteria. Do not assume missing requirements are satisfied. Use the same standard for both methods.')
    if done == total:
        if st.button('Export completed judgments', type='primary'):
            export_judgments(runs, labels, OUTPUT)
            st.success('Saved evaluation/relevance_judgments.csv. Run python evaluation/evaluate.py score in the terminal.')
        st.success('All pooled judgments completed. You can still review and correct labels below.')
    if 'review_position' not in st.session_state or st.session_state.get('review_fingerprint') != fp:
        st.session_state['review_position'] = next((i for i,k in enumerate(keys) if k not in labels), 0)
        st.session_state['review_fingerprint'] = fp
    pos = int(st.session_state['review_position'])
    pos = max(0, min(pos, total-1))
    row = pool.iloc[pos]
    key = keys[pos]
    st.subheader(f"{row['query_id']}: {row['query']}")
    st.caption(f'Candidate {pos+1} of {total} | Job ID {key[1]} | Saved label: {labels.get(key, "Not reviewed")}')
    st.markdown('**Job title**')
    st.text(str(row.get('title', '')))
    st.write('Company:', row.get('company',''))
    st.write('Location:', row.get('location',''), '| Country:', row.get('country',''))
    st.write('Work type:', row.get('work_type',''), '| Category:', row.get('category',''))
    st.markdown('**Full available job description**')
    st.text(str(row.get('description_clean','')))
    def advance(value):
        labels[key] = value
        write_labels(LABELS, labels, fp)
        # Advance to the next unreviewed pair, wrapping around if needed.
        order = list(range(pos+1,total)) + list(range(0,pos))
        st.session_state['review_position'] = next((i for i in order if keys[i] not in labels), pos)
        st.rerun()
    a,b,c,d,e = st.columns(5)
    if a.button('Relevant (1)', type='primary'): advance(1)
    if b.button('Not relevant (0)'): advance(0)
    if c.button('Previous', disabled=pos==0):
        st.session_state['review_position'] = pos-1
        st.rerun()
    if d.button('Next / Skip', disabled=pos==total-1):
        st.session_state['review_position'] = pos+1
        st.rerun()
    if e.button('Next unreviewed', disabled=done==total):
        order = list(range(pos+1,total)) + list(range(0,pos+1))
        st.session_state['review_position'] = next(i for i in order if keys[i] not in labels)
        st.rerun()
    st.caption('Every label is saved immediately to evaluation/pooled_labels.csv. Close and reopen the app to resume.')

if __name__ == '__main__':
    main()
