import json
import os
import numpy as np
from scipy.spatial.distance import cosine

class MicroVectorDB:
    def __init__(self, storage_path="vector_store.json"):
        self.storage_path = storage_path
        self.documents = []  # List of dicts: {"text": str, "metadata": dict}
        self.embeddings = []  # List of lists (floats)
        self.load()

    def add_documents(self, docs, embeds):
        """Adds a list of documents and their corresponding embeddings to the store."""
        assert len(docs) == len(embeds), "Count of documents must match count of embeddings"
        for doc, embed in zip(docs, embeds):
            self.documents.append(doc)
            self.embeddings.append(embed)
        self.save()

    def similarity_search(self, query_embedding, top_k=3):
        """Searches for top_k documents similar to the query embedding."""
        if not self.documents:
            return []
            
        q_vec = np.array(query_embedding)
        db_vecs = np.array(self.embeddings)
        
        # Calculate cosine similarity: 1 - cosine_distance
        # cosine distance between u and v is 1 - (u.v)/(||u|| ||v||)
        # Therefore, cosine similarity is (u.v)/(||u|| ||v||)
        # We can calculate this efficiently with matrix multiplication
        q_norm = np.linalg.norm(q_vec)
        db_norms = np.linalg.norm(db_vecs, axis=1)
        
        # Prevent division by zero
        db_norms[db_norms == 0] = 1.0
        if q_norm == 0:
            q_norm = 1.0
            
        dots = np.dot(db_vecs, q_vec)
        similarities = dots / (db_norms * q_norm)
        
        # Get sorted indices in descending order
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "document": self.documents[idx],
                "score": float(similarities[idx])
            })
        return results

    def save(self):
        """Persists the vector database to a JSON file."""
        data = {
            "documents": self.documents,
            "embeddings": self.embeddings
        }
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self):
        """Loads the vector database from a JSON file if it exists."""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.documents = data.get("documents", [])
                    self.embeddings = data.get("embeddings", [])
            except Exception as e:
                print(f"Error loading vector store: {e}. Starting fresh.")
                self.documents = []
                self.embeddings = []
                
    def clear(self):
        """Clears the database."""
        self.documents = []
        self.embeddings = []
        if os.path.exists(self.storage_path):
            os.remove(self.storage_path)
