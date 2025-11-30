from typing import List, Dict, Set
import numpy as np

class SearchEvaluator:
    @staticmethod
    def precision_at_k(retrieved_docs: List[int], relevant_docs: Set[int], k: int) -> float:
        if k <= 0:
            return 0.0
        
        top_k_retrieved = retrieved_docs[:k]
        relevant_in_top_k = len(set(top_k_retrieved) & relevant_docs)
        return relevant_in_top_k / min(k, len(top_k_retrieved))
    
    @staticmethod
    def recall_at_k(retrieved_docs: List[int], relevant_docs: Set[int], k: int) -> float:
        if len(relevant_docs) == 0:
            return 0.0
        
        top_k_retrieved = retrieved_docs[:k]
        relevant_in_top_k = len(set(top_k_retrieved) & relevant_docs)
        return relevant_in_top_k / len(relevant_docs)
    
    @staticmethod
    def f1_at_k(retrieved_docs: List[int], relevant_docs: Set[int], k: int) -> float:
        precision = SearchEvaluator.precision_at_k(retrieved_docs, relevant_docs, k)
        recall = SearchEvaluator.recall_at_k(retrieved_docs, relevant_docs, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_reciprocal_rank(queries_results: List[Dict]) -> float:
        reciprocal_ranks = []
        
        for query_result in queries_results:
            retrieved_docs = query_result['retrieved']
            relevant_docs = set(query_result['relevant'])
            
            reciprocal_rank = 0.0
            for rank, doc_id in enumerate(retrieved_docs, 1):
                if doc_id in relevant_docs:
                    reciprocal_rank = 1.0 / rank
                    break
            
            reciprocal_ranks.append(reciprocal_rank)
        
        return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    
    @staticmethod
    def average_precision(retrieved_docs: List[int], relevant_docs: Set[int]) -> float:
        if len(relevant_docs) == 0:
            return 0.0
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, doc_id in enumerate(retrieved_docs):
            if doc_id in relevant_docs:
                relevant_count += 1
                precision_at_i = relevant_count / (i + 1)
                precision_sum += precision_at_i
        
        return precision_sum / len(relevant_docs)
    
    @staticmethod
    def mean_average_precision(queries_results: List[Dict]) -> float:
        average_precisions = []
        
        for query_result in queries_results:
            retrieved_docs = query_result['retrieved']
            relevant_docs = set(query_result['relevant'])
            ap = SearchEvaluator.average_precision(retrieved_docs, relevant_docs)
            average_precisions.append(ap)
        
        return np.mean(average_precisions) if average_precisions else 0.0
    
    @staticmethod
    def evaluate_search_results(search_results: List[Dict], ground_truth: Dict[str, Set[int]], k_values: List[int] = [5, 10, 20]) -> Dict:
        evaluation_results = {
            'precision_at_k': {},
            'recall_at_k': {},
            'f1_at_k': {},
            'map': 0.0,
            'mrr': 0.0
        }
        
        queries_results = []
        
        for query_id, results in enumerate(search_results):
            retrieved_docs = [result['document_id'] for result in results]
            relevant_docs = ground_truth.get(str(query_id), set())
            
            queries_results.append({
                'retrieved': retrieved_docs,
                'relevant': relevant_docs
            })
        
        for k in k_values:
            precision_scores = [SearchEvaluator.precision_at_k(qr['retrieved'], qr['relevant'], k) for qr in queries_results]
            recall_scores = [SearchEvaluator.recall_at_k(qr['retrieved'], qr['relevant'], k) for qr in queries_results]
            f1_scores = [SearchEvaluator.f1_at_k(qr['retrieved'], qr['relevant'], k) for qr in queries_results]
            
            evaluation_results['precision_at_k'][f'P@{k}'] = np.mean(precision_scores)
            evaluation_results['recall_at_k'][f'R@{k}'] = np.mean(recall_scores)
            evaluation_results['f1_at_k'][f'F1@{k}'] = np.mean(f1_scores)
        
        evaluation_results['map'] = SearchEvaluator.mean_average_precision(queries_results)
        evaluation_results['mrr'] = SearchEvaluator.mean_reciprocal_rank(queries_results)
        
        return evaluation_results