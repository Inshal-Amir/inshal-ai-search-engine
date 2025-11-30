import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import string
from typing import List, Set

class DocumentPreprocessor:
    def __init__(self, use_stemming: bool = True, custom_stopwords: Set[str] = None):
        self.use_stemming = use_stemming
        self.stemmer = PorterStemmer() if use_stemming else None
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
            
        if custom_stopwords:
            self.stop_words.update(custom_stopwords)
            
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
    
    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        if self.use_stemming and self.stemmer:
            tokens = [self.stemmer.stem(token) for token in tokens]
            
        return tokens
    
    def preprocess_document(self, document: str) -> str:
        tokens = self.tokenize(document)
        return ' '.join(tokens)
    
    def preprocess_documents(self, documents: List[str]) -> List[str]:
        return [self.preprocess_document(doc) for doc in documents]