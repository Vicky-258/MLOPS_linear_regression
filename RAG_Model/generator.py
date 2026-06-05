import re

class ExtractiveGenerator:
    def __init__(self):
        self.stopwords = {
            "the", "is", "at", "which", "on", "in", "for", "a", "an", "and", 
            "or", "of", "to", "how", "what", "where", "who", "why", "with", 
            "are", "about", "can", "you", "i", "your", "my", "our", "me", "this",
            "that", "these", "those", "it", "its", "they", "them", "their", "be",
            "been", "has", "have", "had", "do", "does", "did", "was", "were",
            "hello", "hi", "hey", "there", "greetings", "please", "thanks", "thank",
            "good", "morning", "afternoon", "evening"
        }

    def _get_keywords(self, text):
        """Extracts significant keywords from text, excluding stopwords."""
        words = re.findall(r'[a-z0-9]+', text.lower())
        return [w for w in words if w not in self.stopwords and len(w) > 2]

    def _split_into_sentences(self, text):
        """Splits a text block into individual sentences."""
        # Simple sentence splitter on period/exclamation/question mark followed by space/newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 5]

    def generate(self, query, search_results):
        """Generates an answer based on retrieved documents and the query."""
        if not search_results:
            return "I couldn't find any relevant documents in the knowledge base to answer your question."

        keywords = self._get_keywords(query)
        if not keywords:
            # If no keywords (e.g. general greeting), give a summary of the sources
            sources = list(set(res["document"]["metadata"].get("source", "Unknown") for res in search_results))
            return f"I found some reference materials: {', '.join(sources)}. Please ask a specific question about these topics."

        scored_sentences = []
        seen_sentences = set()

        for idx, res in enumerate(search_results):
            doc = res["document"]
            text = doc["text"]
            source = doc["metadata"].get("source", "Unknown")
            
            sentences = self._split_into_sentences(text)
            for sent in sentences:
                sent_lower = sent.lower()
                
                # Deduplicate exact or very similar sentences
                normalized_sent = re.sub(r'[^a-z0-9]', '', sent_lower)
                if normalized_sent in seen_sentences:
                    continue
                seen_sentences.add(normalized_sent)
                
                # Score sentence based on keyword match
                match_count = sum(1 for kw in keywords if kw in sent_lower)
                
                if match_count > 0:
                    # Score factors:
                    # 1. Number of keyword matches (primary)
                    # 2. Similarity score of the source document chunk (helps pick the most relevant chunks)
                    # 3. Penalty for sentence length (optimal: 15-40 words)
                    words_in_sent = sent.split()
                    len_factor = 1.0
                    if len(words_in_sent) < 8 or len(words_in_sent) > 50:
                        len_factor = 0.6
                        
                    score = (match_count * 2.0) + (res["score"] * 1.5) * len_factor
                    scored_sentences.append({
                        "sentence": sent,
                        "score": score,
                        "source": source,
                        "doc_index": idx
                    })

        if not scored_sentences:
            # Fallback if no specific sentence contains the keywords
            # Summarize the first chunk
            top_chunk = search_results[0]["document"]["text"]
            source = search_results[0]["document"]["metadata"].get("source", "Unknown")
            sentences = self._split_into_sentences(top_chunk)[:3]
            answer = " ".join(sentences)
            return f"Based on {source}:\n\n{answer}"

        # Sort sentences by score descending
        scored_sentences.sort(key=lambda x: x["score"], reverse=True)
        
        # Take the top sentences (up to 4)
        top_sentences = scored_sentences[:4]
        
        # Group sentences by source to format the answer nicely
        by_source = {}
        for item in top_sentences:
            src = item["source"]
            if src not in by_source:
                by_source[src] = []
            by_source[src].append(item["sentence"])

        # Format output
        answer_parts = ["Based on the retrieved context, here is the answer:"]
        
        for src, sents in by_source.items():
            combined_sents = " ".join(sents)
            answer_parts.append(f"- **From {src}**: {combined_sents}")

        return "\n\n".join(answer_parts)
