import unittest
import pandas as pd

from src.extractor import extract_job_info, extract_qualifications, extract_skills
from src.retriever import InternshipSearchEngine


class ExtractorTests(unittest.TestCase):
    def test_extract_skills(self):
        skills = extract_skills("We use Python, SQL, React, and AWS.")
        self.assertIn("Python", skills)
        self.assertIn("SQL", skills)
        self.assertIn("React", skills)
        self.assertIn("AWS", skills)

    def test_extract_qualifications(self):
        qualifications = extract_qualifications(
            "Applicants must be currently enrolled graduate students "
            "pursuing a Master's degree."
        )
        self.assertIn("Graduate student", qualifications)
        self.assertIn("Master's degree", qualifications)

    def test_job_explanation(self):
        job = {
            "title": "Python Software Intern",
            "category": "Software Engineering",
            "description_clean": "Use Python and SQL to build services.",
            "location": "Champaign, IL",
        }
        info = extract_job_info(job, "Python internship", "BM25")
        self.assertIn("Python", info["matched_skills"])
        self.assertTrue(info["explanation"])


class RetrieverTests(unittest.TestCase):
    def test_bm25_search_and_filter(self):
        sample = pd.DataFrame([
            {
                "title": "Python Intern",
                "company": "A",
                "location": "Champaign",
                "category": "Software",
                "work_type": "Remote",
                "description_clean": "Build Python services",
                "search_text": "Python intern build services",
            },
            {
                "title": "Marketing Intern",
                "company": "B",
                "location": "Chicago",
                "category": "Marketing",
                "work_type": "On-Site",
                "description_clean": "Create marketing campaigns",
                "search_text": "marketing intern campaigns",
            },
        ])
        engine = InternshipSearchEngine.__new__(InternshipSearchEngine)
        engine.data_path = None
        engine.model_name = "test"
        engine.embedding_path = None
        engine.df = sample.copy().fillna("").reset_index(drop=True)
        engine.df["job_id"] = engine.df.index.astype(str)
        from src.retriever import BM25Okapi, tokenize
        engine._corpus_tokens = [tokenize(x) for x in engine.df["search_text"]]
        engine._bm25 = BM25Okapi(engine._corpus_tokens)
        engine._model = None
        engine._embeddings = None

        results, _ = engine.search(
            "Python", "BM25", top_k=5, filters={"location": "Champaign"}
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results.iloc[0]["company"], "A")


if __name__ == "__main__":
    unittest.main()
