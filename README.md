# 🔍 Inshal AI Search Engine

A simple NLP-based document search engine utilizing preprocessing techniques alongside TF-IDF and BM25 algorithms to deliver ranked search results. Built as an educational student project, this engine demonstrates the core mechanics of information retrieval — from text preprocessing to ranked document retrieval — using TF-IDF and BM25.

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
git clone https://github.com/Inshal-Amir/inshal-ai-search-engine.git
cd "Inshal AI Search Engine"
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

### Run Demo (Terminal)

```bash
python demo.py
```

### Run Web App

```bash
streamlit run app.py
```

## 📁 Project Structure

```
Inshal AI Search Engine/
├── 📄 README.md
├── 📄 requirements.txt
├── 🌐 app.py                     # Streamlit Web UI (NEW)
├── 🎯 demo.py                    # Terminal demonstration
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
============================================================
               INSHAL AI SEARCH ENGINE
============================================================

Welcome to the Inshal AI Search Engine!
This simple NLP-based search engine uses TF-IDF and BM25
to provide ranked document retrieval results.

------------------------------------------------------------

--- BM25 Algorithm ---

Query: 'machine learning algorithms'
  1. Score: 3.9870
     Document: Machine learning is a subset of artificial intelligence...
     Category: AI/ML
  2. Score: 1.5807
     Document: Python is a popular programming language for data analysis...
     Category: Programming
  3. Score: 1.2177
     Document: Computer vision enables machines to interpret visual...
     Category: AI/ML

=== Inshal AI Search Engine Evaluation ===

Evaluation Results:
------------------------------
  Precision@5: 0.8000
  Recall@5: 0.9500
  F1@5: 0.8700
  MAP: 0.9508
  MRR: 1.0000

============================================================
         Thank you for using Inshal AI Search Engine
============================================================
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

- Built for educational purposes as a student NLP project
- Inspired by classic information retrieval textbooks and research papers
- Uses NLTK for robust text preprocessing capabilities
- Open-source libraries: [NLTK](https://www.nltk.org/) (Apache 2.0), [NumPy](https://numpy.org/) (BSD)

---

> **Inshal AI Search Engine** — A student NLP project showcasing TF-IDF, BM25, and ranked document retrieval.

⭐ **Star this repo** if it helped you learn about search engines and information retrieval!

[![Star History Chart](https://api.star-history.com/svg?repos=Inshal-Amir/inshal-ai-search-engine&type=Date)](https://star-history.com/#Inshal-Amir/inshal-ai-search-engine&Date)