from typing import List, Dict, Tuple, Optional
import numpy as np
from .preprocessor import DocumentPreprocessor
from .tfidf import TFIDFSearchEngine
from .bm25 import BM25

class DocumentSearchEngine:
    def __init__(self, algorithm: str = 'tfidf', **kwargs):
        self.algorithm = algorithm
        self.preprocessor = DocumentPreprocessor()
        self.raw_documents = []
        self.processed_documents = []
        self.document_metadata = []
        
        if algorithm == 'tfidf':
            self.engine = TFIDFSearchEngine(**kwargs)
        elif algorithm == 'bm25':
            self.engine = BM25(**kwargs)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    def add_documents(self, documents: List[str], metadata: Optional[List[Dict]] = None) -> None:
        self.raw_documents.extend(documents)
        
        if metadata:
            self.document_metadata.extend(metadata)
        else:
            self.document_metadata.extend([{}] * len(documents))
        
        processed = self.preprocessor.preprocess_documents(documents)
        self.processed_documents.extend(processed)
    
    def build_index(self) -> None:
        if self.algorithm == 'tfidf':
            self.engine.fit(self.processed_documents)
        elif self.algorithm == 'bm25':
            tokenized_docs = [self.preprocessor.tokenize(doc) for doc in self.raw_documents]
            self.engine.fit(tokenized_docs)
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if self.algorithm == 'tfidf':
            processed_query = self.preprocessor.preprocess_document(query)
            results = self.engine.search(processed_query, top_k)
        elif self.algorithm == 'bm25':
            query_tokens = self.preprocessor.tokenize(query)
            results = self.engine.search(query_tokens, top_k)
        
        search_results = []
        for doc_idx, score in results:
            if score > 0:
                result = {
                    'document_id': doc_idx,
                    'score': score,
                    'document': self.raw_documents[doc_idx],
                    'metadata': self.document_metadata[doc_idx] if doc_idx < len(self.document_metadata) else {}
                }
                search_results.append(result)
        
        return search_results
    
    def get_document_count(self) -> int:
        return len(self.raw_documents)
    
    def get_document(self, doc_id: int) -> str:
        if 0 <= doc_id < len(self.raw_documents):
            return self.raw_documents[doc_id]
        raise IndexError(f"Document ID {doc_id} out of range")