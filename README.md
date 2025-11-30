# 🔍 Simple Document Search Engine

A lightweight, educational implementation of TF-IDF and BM25 search algorithms for text document retrieval. Perfect for learning information retrieval fundamentals and understanding how search engines work under the hood.

![Python](https://img.shields.io/badge/python-v3.7+-blue.svg)
![NLTK](https://img.shields.io/badge/NLTK-3.9+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## ✨ Features

- 🤖 **Dual Algorithm Support**: TF-IDF with cosine similarity & BM25 ranking
- 📝 **Smart Preprocessing**: Tokenization, stemming, and stopword removal
- 📊 **Comprehensive Evaluation**: Precision@K, Recall@K, F1@K, MAP, MRR metrics
- 🎯 **Clean API**: Simple, intuitive interface for adding documents and searching
- 🚀 **Zero Heavy Dependencies**: Built with minimal requirements (NLTK + NumPy)

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/simpleDocumentSearch.git
cd simpleDocumentSearch
pip install -r requirements.txt
```

### Basic Usage

```python
from search_engine.engine import DocumentSearchEngine

# Initialize search engine
engine = DocumentSearchEngine(algorithm='bm25')

# Add documents
documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Python is great for data science and AI development"
]
engine.add_documents(documents)
engine.build_index()

# Search
results = engine.search("machine learning AI", top_k=3)
for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Document: {result['document']}")
```

### Run Demo

```bash
python demo.py
```

## 📁 Project Structure

```
simpleDocumentSearch/
├── 📄 README.md
├── 📄 requirements.txt
├── 🎯 demo.py                    # Interactive demonstration
└── search_engine/
    ├── 🧠 engine.py              # Main search engine interface
    ├── 🔧 preprocessor.py        # Text preprocessing pipeline
    ├── 📊 tfidf.py               # TF-IDF implementation
    ├── 🎯 bm25.py                # BM25 ranking algorithm
    └── 📈 evaluation.py          # Evaluation metrics
```

## 🔧 Algorithms Implemented

### TF-IDF (Term Frequency-Inverse Document Frequency)
- **Term Frequency**: How often a term appears in a document
- **Inverse Document Frequency**: How rare/common a term is across all documents
- **Cosine Similarity**: Measures document similarity in vector space

### BM25 (Best Matching 25)
- **Probabilistic Model**: More sophisticated than TF-IDF
- **Tunable Parameters**: k₁ (term frequency saturation) and b (length normalization)
- **Length Normalization**: Accounts for document length variations

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Precision@K** | Relevant documents in top-K results |
| **Recall@K** | Fraction of relevant documents retrieved in top-K |
| **F1@K** | Harmonic mean of Precision@K and Recall@K |
| **MAP** | Mean Average Precision across all queries |
| **MRR** | Mean Reciprocal Rank of first relevant result |

## 🎯 Example Output

```
=== BM25 Search Results ===

Query: 'machine learning algorithms'
  1. Score: 3.9870 - Machine learning is a subset of artificial intelligence...
  2. Score: 1.5807 - Python is a popular programming language for data analysis...
  3. Score: 1.2177 - Computer vision enables machines to interpret visual...

Evaluation Results:
  Precision@5: 0.8000
  Recall@5: 0.9500
  F1@5: 0.8700
  MAP: 0.9508
  MRR: 1.0000
```

## 🛠️ Customization

### Algorithm Selection
```python
# Use TF-IDF
engine = DocumentSearchEngine(algorithm='tfidf', max_features=5000)

# Use BM25 with custom parameters
engine = DocumentSearchEngine(algorithm='bm25', k1=1.2, b=0.75)
```

### Custom Preprocessing
```python
from search_engine.preprocessor import DocumentPreprocessor

preprocessor = DocumentPreprocessor(
    use_stemming=True,
    custom_stopwords={'custom', 'words'}
)
```

## 📚 What You'll Learn

- **Information Retrieval Basics**: Understanding how search engines rank documents
- **Vector Space Models**: Document representation in high-dimensional space
- **Text Preprocessing**: Tokenization, normalization, and feature extraction
- **Ranking Algorithms**: TF-IDF vs BM25 comparison and use cases
- **Evaluation Methods**: How to measure search engine effectiveness

## 🎓 Educational Use Cases

- **CS Students**: Learn IR fundamentals before tackling complex systems
- **Data Scientists**: Understand text retrieval for recommendation systems
- **Researchers**: Baseline implementation for comparison studies
- **Developers**: Foundation for building domain-specific search tools

## 🚀 Performance

- **Lightweight**: Minimal memory footprint for small to medium datasets
- **Fast**: Efficient sparse matrix operations and optimized algorithms
- **Scalable**: Easily extensible for larger document collections
- **Educational**: Clear, readable code with comprehensive comments

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add new ranking algorithms (e.g., Okapi BM11, Language Models)
- Implement dense embeddings (Word2Vec, BERT)
- Add more evaluation metrics
- Optimize performance for large datasets

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built for educational purposes to demonstrate IR concepts
- Inspired by classic information retrieval textbooks and research papers
- Uses NLTK for robust text preprocessing capabilities

---

⭐ **Star this repo** if it helped you learn about search engines and information retrieval!

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/simpleDocumentSearch&type=Date)](https://star-history.com/#yourusername/simpleDocumentSearch&Date)