import os
import unittest
import numpy as np

from embeddings import OfflineEmbedder
from vector_db import MicroVectorDB
from generator import ExtractiveGenerator
from rag_engine import MicroRAGEngine
from logger import MicroRAGLogger

class TestMicroRAGComponents(unittest.TestCase):
    def setUp(self):
        self.test_db_path = "test_vector_store.json"
        # Ensure clean state
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)

    def tearDown(self):
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)

    def test_embeddings(self):
        embedder = OfflineEmbedder(dimension=384)
        
        # Test dimensionality
        vec1 = embedder.embed_text("Runway 09L is open for landing.")
        self.assertEqual(len(vec1), 384)
        
        # Test determinism
        vec2 = embedder.embed_text("Runway 09L is open for landing.")
        np.testing.assert_array_almost_equal(vec1, vec2)
        
        # Test similarity of same text
        sim = embedder.similarity(vec1, vec2)
        self.assertAlmostEqual(sim, 1.0, places=5)
        
        # Test empty text
        empty_vec = embedder.embed_text("")
        self.assertEqual(sum(empty_vec), 0.0)

    def test_vector_db(self):
        db = MicroVectorDB(storage_path=self.test_db_path)
        embedder = OfflineEmbedder(dimension=384)

        docs = [
            {"text": "The quick brown fox jumps over the lazy dog.", "metadata": {"source": "fox.txt"}},
            {"text": "Runway inspection completed. Visual inspection shows clear surface.", "metadata": {"source": "runway.txt"}},
            {"text": "Python is an interpreted high-level programming language.", "metadata": {"source": "python.txt"}}
        ]
        
        embeds = [embedder.embed_text(d["text"]) for d in docs]
        db.add_documents(docs, embeds)

        # Retrieve
        query_text = "runway inspection surface"
        q_embed = embedder.embed_text(query_text)
        results = db.similarity_search(q_embed, top_k=2)

        self.assertEqual(len(results), 2)
        # The runway document should have the highest similarity score
        self.assertEqual(results[0]["document"]["metadata"]["source"], "runway.txt")
        self.assertTrue(results[0]["score"] > results[1]["score"])

    def test_chunking(self):
        engine = MicroRAGEngine(db_path=self.test_db_path)
        text = "This is a simple text document designed to test the chunker performance. It has multiple words."
        
        # Test character-based sliding window
        chunks = engine.chunk_text(text, chunk_size=30, chunk_overlap=10)
        self.assertTrue(len(chunks) > 1)
        for chunk in chunks:
            self.assertTrue(len(chunk) <= 30)

    def test_generator(self):
        generator = ExtractiveGenerator()
        
        search_results = [
            {
                "document": {
                    "text": "Runway 09L surface is covered in water due to heavy rain. Pilots should expect low braking action.",
                    "metadata": {"source": "runway_report.txt"}
                },
                "score": 0.85
            },
            {
                "document": {
                    "text": "Weather report shows clear skies. Visual landing is permitted.",
                    "metadata": {"source": "weather_report.txt"}
                },
                "score": 0.35
            }
        ]

        # Case 1: Matching query
        query = "What is the runway surface condition?"
        answer = generator.generate(query, search_results)
        
        self.assertIn("Runway 09L surface is covered in water", answer)
        self.assertIn("runway_report.txt", answer)
        self.assertNotIn("weather_report.txt", answer)  # Low score, no surface keyword

        # Case 2: Greeting/No keyword query
        query_none = "Hello there!"
        answer_none = generator.generate(query_none, search_results)
        self.assertIn("reference materials", answer_none)

    def test_logger(self):
        # We will write temporary log files
        temp_log_dir = "temp_mlruns"
        logger = MicroRAGLogger(log_dir=temp_log_dir)
        
        try:
            # Ingestion log
            logger.log_ingest_run("test.txt", 5, 500, 100, 0.052)
            exps = logger.get_experiments()
            self.assertEqual(len(exps), 1)
            self.assertEqual(exps[0]["type"], "ingestion")
            self.assertEqual(exps[0]["metrics"]["chunks_count"], 5)

            # Query log
            logger.log_query(
                query_text="What is runway?",
                answer="Runway is open.",
                retrieved_sources=[{"document": {"text": "Runway is open.", "metadata": {"source": "test.txt"}}, "score": 0.9}],
                latency_breakdown={"embed": 0.005, "retrieve": 0.002, "generate": 0.010, "total": 0.017},
                top_k=1
            )
            
            queries = logger.get_query_logs()
            self.assertEqual(len(queries), 1)
            self.assertEqual(queries[0]["query"], "What is runway?")
            
            # Feedback update
            q_id = queries[0]["query_id"]
            logger.update_feedback(q_id, "up")
            queries_updated = logger.get_query_logs()
            self.assertEqual(queries_updated[0]["feedback"], "up")
            
            # Summary
            summary = logger.get_metrics_summary()
            self.assertEqual(summary["total_queries"], 1)
            self.assertEqual(summary["thumbs_up_count"], 1)
            self.assertEqual(summary["total_ingestions"], 1)
            
        finally:
            # Clean up
            if os.path.exists(os.path.join(temp_log_dir, "experiments.json")):
                os.remove(os.path.join(temp_log_dir, "experiments.json"))
            if os.path.exists(os.path.join(temp_log_dir, "queries.json")):
                os.remove(os.path.join(temp_log_dir, "queries.json"))
            if os.path.exists(temp_log_dir):
                os.rmdir(temp_log_dir)

if __name__ == '__main__':
    unittest.main()
