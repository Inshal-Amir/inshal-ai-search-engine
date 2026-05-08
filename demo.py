#!/usr/bin/env python3

from search_engine.engine import DocumentSearchEngine
from search_engine.evaluation import SearchEvaluator

def print_header():
    print("=" * 60)
    print(" " * 15 + "INSHAL AI SEARCH ENGINE")
    print("=" * 60)
    print("\nWelcome to the Inshal AI Search Engine!")
    print("This simple NLP-based search engine uses TF-IDF and BM25")
    print("to provide ranked document retrieval results.\n")
    print("-" * 60 + "\n")

def print_footer():
    print("=" * 60)
    print(" " * 14 + "Thank you for using Inshal AI Search Engine")
    print("=" * 60 + "\n")

def create_sample_documents():
    return [
        "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
        "Deep learning uses neural networks with multiple layers to process data.",
        "Natural language processing helps computers understand human language.",
        "Computer vision enables machines to interpret visual information from images.",
        "Reinforcement learning teaches agents to make decisions through trial and error.",
        "Data science combines statistics, programming, and domain expertise.",
        "Python is a popular programming language for data analysis and machine learning.",
        "Neural networks are inspired by the structure of the human brain.",
        "Supervised learning uses labeled data to train predictive models.",
        "Unsupervised learning finds patterns in data without labeled examples.",
        "The internet revolutionized how we communicate and access information.",
        "Social media platforms connect people across the globe instantly.",
        "Cloud computing provides scalable computing resources over the internet.",
        "Cybersecurity protects digital systems from malicious attacks.",
        "Blockchain technology enables secure and decentralized transactions."
    ]

def create_sample_metadata():
    return [
        {"category": "AI/ML", "author": "AI Expert", "year": 2023},
        {"category": "AI/ML", "author": "DL Researcher", "year": 2023},
        {"category": "AI/ML", "author": "NLP Specialist", "year": 2022},
        {"category": "AI/ML", "author": "CV Expert", "year": 2023},
        {"category": "AI/ML", "author": "RL Researcher", "year": 2022},
        {"category": "Data Science", "author": "Data Scientist", "year": 2023},
        {"category": "Programming", "author": "Python Dev", "year": 2023},
        {"category": "AI/ML", "author": "Neural Net Expert", "year": 2022},
        {"category": "AI/ML", "author": "ML Engineer", "year": 2023},
        {"category": "AI/ML", "author": "ML Researcher", "year": 2022},
        {"category": "Technology", "author": "Tech Writer", "year": 2021},
        {"category": "Technology", "author": "Social Media Expert", "year": 2023},
        {"category": "Technology", "author": "Cloud Engineer", "year": 2023},
        {"category": "Security", "author": "Security Expert", "year": 2023},
        {"category": "Technology", "author": "Blockchain Dev", "year": 2022}
    ]

def demo_search_engine():
    print_header()
    
    documents = create_sample_documents()
    metadata = create_sample_metadata()
    
    print(f"Sample dataset: {len(documents)} documents\n")
    
    algorithms = ['tfidf', 'bm25']
    
    for algorithm in algorithms:
        print(f"--- {algorithm.upper()} Algorithm ---")
        
        engine = DocumentSearchEngine(algorithm=algorithm)
        engine.add_documents(documents, metadata)
        engine.build_index()
        
        queries = [
            "machine learning algorithms",
            "neural networks brain",
            "data analysis python",
            "computer vision images",
            "internet technology"
        ]
        
        for query in queries:
            print(f"\nQuery: '{query}'")
            results = engine.search(query, top_k=3)
            
            for i, result in enumerate(results, 1):
                doc_preview = result['document'][:80] + "..." if len(result['document']) > 80 else result['document']
                print(f"  {i}. Score: {result['score']:.4f}")
                print(f"     Document: {doc_preview}")
                print(f"     Category: {result['metadata'].get('category', 'N/A')}")
        
        print("\n" + "="*60 + "\n")

def demo_evaluation():
    print("=== Inshal AI Search Engine Evaluation ===\n")
    
    sample_ground_truth = {
        "0": {0, 1, 7, 8},
        "1": {1, 7, 8},
        "2": {6, 5},
        "3": {3},
        "4": {10, 11, 12, 14}
    }
    
    sample_search_results = [
        [{"document_id": 0}, {"document_id": 1}, {"document_id": 2}, {"document_id": 7}, {"document_id": 8}],
        [{"document_id": 1}, {"document_id": 7}, {"document_id": 0}, {"document_id": 8}, {"document_id": 2}],
        [{"document_id": 6}, {"document_id": 5}, {"document_id": 0}, {"document_id": 1}, {"document_id": 3}],
        [{"document_id": 3}, {"document_id": 0}, {"document_id": 1}, {"document_id": 4}, {"document_id": 2}],
        [{"document_id": 10}, {"document_id": 11}, {"document_id": 12}, {"document_id": 0}, {"document_id": 14}]
    ]
    
    evaluation_results = SearchEvaluator.evaluate_search_results(
        sample_search_results, 
        sample_ground_truth, 
        k_values=[1, 3, 5]
    )
    
    print("Evaluation Results:")
    print("-" * 30)
    
    for metric_type, scores in evaluation_results.items():
        if isinstance(scores, dict):
            print(f"{metric_type.replace('_', ' ').title()}:")
            for k, score in scores.items():
                print(f"  {k}: {score:.4f}")
        else:
            print(f"{metric_type.upper()}: {scores:.4f}")
    
    print()

if __name__ == "__main__":
    demo_search_engine()
    demo_evaluation()
    print_footer()