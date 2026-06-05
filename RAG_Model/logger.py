import os
import json
import uuid
import time

class MicroRAGLogger:
    def __init__(self, log_dir="mlruns"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.experiments_file = os.path.join(self.log_dir, "experiments.json")
        self.query_logs_file = os.path.join(self.log_dir, "queries.json")

    def _read_json(self, file_path):
        if not os.path.exists(file_path):
            return []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _write_json(self, file_path, data):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def log_ingest_run(self, filename, chunks_count, chunk_size, chunk_overlap, latency_seconds):
        """Logs an ingestion experiment run."""
        runs = self._read_json(self.experiments_file)
        
        run_data = {
            "run_id": str(uuid.uuid4())[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "ingestion",
            "parameters": {
                "filename": filename,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap
            },
            "metrics": {
                "chunks_count": chunks_count,
                "latency_seconds": latency_seconds
            }
        }
        
        runs.insert(0, run_data) # Add to the beginning (latest first)
        self._write_json(self.experiments_file, runs)
        return run_data

    def log_query(self, query_text, answer, retrieved_sources, latency_breakdown, top_k):
        """Logs a query evaluation run."""
        queries = self._read_json(self.query_logs_file)
        
        query_data = {
            "query_id": str(uuid.uuid4())[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "query": query_text,
            "answer": answer,
            "top_k": top_k,
            "sources": [
                {
                    "source": res["document"]["metadata"].get("source", "Unknown"),
                    "chunk_index": res["document"]["metadata"].get("chunk_index", 0),
                    "score": res["score"]
                }
                for res in retrieved_sources
            ],
            "metrics": {
                "embed_latency_seconds": latency_breakdown.get("embed", 0),
                "retrieve_latency_seconds": latency_breakdown.get("retrieve", 0),
                "generate_latency_seconds": latency_breakdown.get("generate", 0),
                "total_latency_seconds": latency_breakdown.get("total", 0)
            },
            "feedback": None  # Will be updated to 'up' or 'down' by user
        }
        
        queries.insert(0, query_data)
        self._write_json(self.query_logs_file, queries)
        
        # Also log to experiment tracking as a query run type
        runs = self._read_json(self.experiments_file)
        run_data = {
            "run_id": query_data["query_id"],
            "timestamp": query_data["timestamp"],
            "type": "query_evaluation",
            "parameters": {
                "query": query_text[:30] + "..." if len(query_text) > 30 else query_text,
                "top_k": top_k
            },
            "metrics": {
                "latency_seconds": query_data["metrics"]["total_latency_seconds"],
                "score_mean": float(sum(res["score"] for res in retrieved_sources) / len(retrieved_sources)) if retrieved_sources else 0.0
            }
        }
        runs.insert(0, run_data)
        self._write_json(self.experiments_file, runs)
        
        return query_data

    def update_feedback(self, query_id, feedback_value):
        """Updates user feedback ('up' or 'down') for a logged query."""
        queries = self._read_json(self.query_logs_file)
        updated = False
        for q in queries:
            if q["query_id"] == query_id:
                q["feedback"] = feedback_value
                updated = True
                break
        if updated:
            self._write_json(self.query_logs_file, queries)
        return updated

    def get_experiments(self):
        return self._read_json(self.experiments_file)

    def get_query_logs(self):
        return self._read_json(self.query_logs_file)

    def get_metrics_summary(self):
        """Aggregates metrics for performance monitoring."""
        queries = self._read_json(self.query_logs_file)
        experiments = self._read_json(self.experiments_file)
        
        total_queries = len(queries)
        if total_queries == 0:
            avg_latency = 0.0
            thumbs_up = 0
            thumbs_down = 0
        else:
            avg_latency = sum(q["metrics"]["total_latency_seconds"] for q in queries) / total_queries
            thumbs_up = sum(1 for q in queries if q["feedback"] == "up")
            thumbs_down = sum(1 for q in queries if q["feedback"] == "down")

        ingestions = [e for e in experiments if e["type"] == "ingestion"]
        total_ingestions = len(ingestions)
        avg_ingest_latency = sum(i["metrics"]["latency_seconds"] for i in ingestions) / total_ingestions if total_ingestions > 0 else 0.0

        return {
            "total_queries": total_queries,
            "avg_query_latency_seconds": avg_latency,
            "thumbs_up_count": thumbs_up,
            "thumbs_down_count": thumbs_down,
            "total_ingestions": total_ingestions,
            "avg_ingest_latency_seconds": avg_ingest_latency
        }
