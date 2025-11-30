import numpy as np
import math
from collections import defaultdict, Counter
from typing import List, Dict, Tuple
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity

class TFIDFSearchEngine:
    def __init__(self, max_features: int = 10000):
        self.tfidf = CustomTFIDF()
        self.document_vectors = None
        self.documents = None
        self.tokenized_docs = None
    
    def fit(self, documents: List[str]) -> None:
        self.documents = documents
        # Simple tokenization for demo
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        self.document_vectors = self.tfidf.fit_transform(self.tokenized_docs)
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if self.document_vectors is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        query_tokens = [query.lower().split()]
        query_vector = self.tfidf.transform(query_tokens)[0]
        
        # Compute cosine similarity manually
        similarities = []
        for doc_vec in self.document_vectors:
            dot_product = np.dot(query_vector, doc_vec)
            query_norm = np.linalg.norm(query_vector)
            doc_norm = np.linalg.norm(doc_vec)
            
            if query_norm == 0 or doc_norm == 0:
                similarities.append(0.0)
            else:
                similarities.append(dot_product / (query_norm * doc_norm))
        
        similarities = np.array(similarities)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [(idx, similarities[idx]) for idx in top_indices if similarities[idx] > 0]
        
        return results
    
    def get_feature_names(self) -> List[str]:
        return list(self.tfidf.vocabulary.keys())

class CustomTFIDF:
    def __init__(self):
        self.vocabulary = {}
        self.idf = {}
        self.doc_count = 0
        self.documents = []
        
    def _compute_tf(self, doc_tokens: List[str]) -> Dict[str, float]:
        tf = Counter(doc_tokens)
        doc_length = len(doc_tokens)
        return {term: count / doc_length for term, count in tf.items()}
    
    def _compute_idf(self, documents: List[List[str]]) -> Dict[str, float]:
        idf = {}
        doc_count = len(documents)
        
        all_terms = set()
        for doc in documents:
            all_terms.update(doc)
        
        for term in all_terms:
            containing_docs = sum(1 for doc in documents if term in doc)
            idf[term] = math.log(doc_count / containing_docs)
        
        return idf
    
    def fit(self, documents: List[List[str]]) -> None:
        self.documents = documents
        self.doc_count = len(documents)
        self.idf = self._compute_idf(documents)
        
        vocab = set()
        for doc in documents:
            vocab.update(doc)
        self.vocabulary = {term: idx for idx, term in enumerate(sorted(vocab))}
    
    def transform(self, documents: List[List[str]]) -> np.ndarray:
        tfidf_matrix = np.zeros((len(documents), len(self.vocabulary)))
        
        for doc_idx, doc_tokens in enumerate(documents):
            tf = self._compute_tf(doc_tokens)
            
            for term, tf_score in tf.items():
                if term in self.vocabulary:
                    term_idx = self.vocabulary[term]
                    idf_score = self.idf.get(term, 0)
                    tfidf_matrix[doc_idx, term_idx] = tf_score * idf_score
        
        return tfidf_matrix
    
    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        self.fit(documents)
        return self.transform(documents)