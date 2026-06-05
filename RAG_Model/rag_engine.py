import os
import subprocess
import time
from embeddings import OfflineEmbedder
from vector_db import MicroVectorDB
from generator import ExtractiveGenerator

class MicroRAGEngine:
    def __init__(self, db_path="vector_store.json"):
        self.embedder = OfflineEmbedder()
        self.vector_db = MicroVectorDB(db_path)
        self.generator = ExtractiveGenerator()

    def _parse_pdf(self, file_path):
        """Uses system pdftotext to extract text from a PDF file."""
        try:
            # Run pdftotext input_file - (dash outputs to stdout)
            result = subprocess.run(
                ["pdftotext", file_path, "-"],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"pdftotext failed on {file_path}: {e.stderr}")
        except FileNotFoundError:
            raise RuntimeError("pdftotext utility is not installed or not in PATH.")

    def chunk_text(self, text, chunk_size=500, chunk_overlap=100):
        """Splits text into chunks using a character-based sliding window."""
        chunks = []
        if not text:
            return chunks
            
        # Clean double newlines and double spaces
        text = " ".join(text.split())
        
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move window forward
            start += (chunk_size - chunk_overlap)
            
        return chunks

    def ingest_file(self, file_path, chunk_size=500, chunk_overlap=100):
        """Loads, chunks, embeds, and indexes a file."""
        start_time = time.time()
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        file_ext = os.path.splitext(file_path)[1].lower()
        filename = os.path.basename(file_path)
        
        # Load text content
        if file_ext == ".pdf":
            text_content = self._parse_pdf(file_path)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text_content = f.read()
                
        # Split into chunks
        chunks = self.chunk_text(text_content, chunk_size, chunk_overlap)
        
        docs = []
        embeds = []
        
        # Embed chunks
        for idx, chunk in enumerate(chunks):
            doc = {
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "char_count": len(chunk)
                }
            }
            embed = self.embedder.embed_text(chunk)
            docs.append(doc)
            embeds.append(embed)
            
        # Index in Vector DB
        if docs:
            self.vector_db.add_documents(docs, embeds)
            
        ingest_latency = time.time() - start_time
        return {
            "filename": filename,
            "chunks_count": len(chunks),
            "latency_seconds": ingest_latency
        }

    def query(self, query_text, top_k=3):
        """Executes a query through the RAG pipeline with latency monitoring."""
        start_time = time.time()
        
        # 1. Embed Query
        embed_start = time.time()
        query_embedding = self.embedder.embed_text(query_text)
        embed_latency = time.time() - embed_start
        
        # 2. Similarity Search
        retrieve_start = time.time()
        search_results = self.vector_db.similarity_search(query_embedding, top_k=top_k)
        retrieve_latency = time.time() - retrieve_start
        
        # 3. Generate Answer
        gen_start = time.time()
        answer = self.generator.generate(query_text, search_results)
        gen_latency = time.time() - gen_start
        
        total_latency = time.time() - start_time
        
        return {
            "query": query_text,
            "answer": answer,
            "search_results": search_results,
            "latency": {
                "embed": embed_latency,
                "retrieve": retrieve_latency,
                "generate": gen_latency,
                "total": total_latency
            }
        }
        
    def clear(self):
        """Clears the indexed database."""
        self.vector_db.clear()
        
    def get_stats(self):
        """Returns storage statistics."""
        return {
            "total_chunks": len(self.vector_db.documents),
            "unique_documents": list(set(doc["metadata"]["source"] for doc in self.vector_db.documents))
        }
