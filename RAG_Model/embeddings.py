import numpy as np
import hashlib
import re

class OfflineEmbedder:
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.word_cache = {}

    def _word_to_vector(self, word):
        """Generates a deterministic unit vector for a given word using its hash as seed."""
        if word in self.word_cache:
            return self.word_cache[word]
            
        # Get md5 hash of the word
        h = hashlib.md5(word.encode('utf-8')).digest()
        
        # Use first 4 bytes as a deterministic seed for numpy
        seed = int.from_bytes(h[:4], byteorder='big')
        rng = np.random.default_rng(seed)
        
        # Draw from standard normal distribution
        vec = rng.normal(loc=0.0, scale=1.0, size=self.dimension)
        
        # Normalize to unit length
        norm = np.linalg.norm(vec)
        unit_vec = vec / norm if norm > 0 else vec
        
        self.word_cache[word] = unit_vec
        return unit_vec

    def embed_text(self, text):
        """Computes a normalized dense vector for a document by averaging its word vectors."""
        # Clean and tokenize text
        text = text.lower()
        words = re.findall(r'[a-z0-9]+', text)
        
        if not words:
            return np.zeros(self.dimension).tolist()
            
        # Sum word vectors
        word_vectors = [self._word_to_vector(word) for word in words]
        doc_vector = np.sum(word_vectors, axis=0)
        
        # Normalize
        norm = np.linalg.norm(doc_vector)
        unit_doc_vector = doc_vector / norm if norm > 0 else doc_vector
        
        return unit_doc_vector.tolist()

    def similarity(self, vec1, vec2):
        """Computes cosine similarity between two vectors."""
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return float(np.dot(v1, v2) / (norm1 * norm2))
