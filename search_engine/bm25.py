import math
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple

class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.doc_lengths = []
        self.avg_doc_length = 0
        self.doc_frequencies = {}
        self.idf = {}
        self.doc_count = 0
        
    def fit(self, documents: List[List[str]]) -> None:
        self.documents = documents
        self.doc_count = len(documents)
        self.doc_lengths = [len(doc) for doc in documents]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        
        df = {}
        for doc in documents:
            unique_terms = set(doc)
            for term in unique_terms:
                df[term] = df.get(term, 0) + 1
        
        self.doc_frequencies = df
        
        for term, freq in df.items():
            self.idf[term] = math.log((self.doc_count - freq + 0.5) / (freq + 0.5))
    
    def _score_document(self, query_terms: List[str], doc_idx: int) -> float:
        doc = self.documents[doc_idx]
        doc_length = self.doc_lengths[doc_idx]
        term_counts = Counter(doc)
        
        score = 0.0
        for term in query_terms:
            if term in term_counts:
                tf = term_counts[term]
                idf = self.idf.get(term, 0)
                
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
                
                score += idf * (numerator / denominator)
        
        return score
    
    def search(self, query: List[str], top_k: int = 10) -> List[Tuple[int, float]]:
        if not self.documents:
            raise ValueError("Model not fitted. Call fit() first.")
        
        scores = []
        for doc_idx in range(len(self.documents)):
            score = self._score_document(query, doc_idx)
            scores.append((doc_idx, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]