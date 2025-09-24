"""
Retriever module for query processing and context retrieval.

This module combines the embedder and vector store to retrieve
relevant movie plot chunks based on user queries.
"""

from typing import List, Dict, Any, Optional
import numpy as np
try:
    from .embedder import Embedder
    from .vector_store import MovieVectorStore
except ImportError:
    from embedder import Embedder
    from vector_store import MovieVectorStore


class MovieRetriever:
    """Retriever for finding relevant movie plot chunks."""
    
    def __init__(self, embedder: Embedder, vector_store: MovieVectorStore):
        """
        Initialize retriever with embedder and vector store.
        
        Args:
            embedder: Embedder instance for creating query embeddings
            vector_store: Vector store containing movie chunks
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.embedding_dimension = embedder.embedding_dimension
        
        print(f"Initialized retriever with {vector_store.get_stats()['total_vectors']} chunks")
    
    def retrieve(self, query: str, k: int = 5, min_similarity: float = 0.1) -> List[Dict[str, Any]]:
        """
        Retrieve relevant movie chunks for a query.
        
        Args:
            query: User query string
            k: Number of chunks to retrieve
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of relevant chunks with metadata and scores
        """
        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        # Create query embedding
        query_embedding = self.embedder.embed_query(query)
        
        # Search vector store
        results = self.vector_store.search_movies(query_embedding, k)
        
        # Filter by minimum similarity
        filtered_results = [
            result for result in results
            if result['similarity_score'] >= min_similarity
        ]
        
        # Add query information
        for result in filtered_results:
            result['query'] = query
            result['retrieval_method'] = 'semantic_similarity'
        
        print(f"Retrieved {len(filtered_results)} relevant chunks for query: '{query}'")
        
        return filtered_results
    
    def retrieve_diverse(self, query: str, k: int = 5, diversity_threshold: float = 0.8) -> List[Dict[str, Any]]:
        """
        Retrieve diverse movie chunks, avoiding too many from the same movie.
        
        Args:
            query: User query string
            k: Number of chunks to retrieve
            diversity_threshold: Similarity threshold for diversification
            
        Returns:
            List of diverse relevant chunks
        """
        # Get more results than needed
        initial_results = self.retrieve(query, k * 2, min_similarity=0.05)
        
        if not initial_results:
            return []
        
        # Diversify by movie
        diverse_results = []
        seen_movies = set()
        movie_counts = {}
        
        for result in initial_results:
            movie_title = result['title']
            
            # Limit chunks per movie (max 2 chunks per movie for diversity)
            if movie_counts.get(movie_title, 0) >= 2:
                continue
            
            diverse_results.append(result)
            movie_counts[movie_title] = movie_counts.get(movie_title, 0) + 1
            
            if len(diverse_results) >= k:
                break
        
        print(f"Diversified results: {len(diverse_results)} chunks from {len(movie_counts)} movies")
        
        return diverse_results
    
    def retrieve_by_movie(self, movie_title: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from a specific movie.
        
        Args:
            movie_title: Title of the movie
            k: Number of chunks to retrieve
            
        Returns:
            List of chunks from the specified movie
        """
        # Get all chunks and filter by movie title
        all_metadata = self.vector_store.metadata
        
        movie_chunks = []
        for i, meta in enumerate(all_metadata):
            if movie_title.lower() in meta['title'].lower():
                # Get embedding for this chunk
                chunk_data = {
                    'title': meta['title'],
                    'year': meta['year'],
                    'genre': meta['genre'],
                    'director': meta['director'],
                    'chunk_text': meta['chunk_text'],
                    'chunk_index': meta['chunk_index'],
                    'similarity_score': 1.0,  # Perfect match for movie title
                    'distance': 0.0
                }
                movie_chunks.append(chunk_data)
        
        # Sort by chunk index and limit
        movie_chunks.sort(key=lambda x: x.get('chunk_index', 0))
        
        return movie_chunks[:k]
    
    def get_similar_movies(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Get movies similar to the query (unique movies only).
        
        Args:
            query: User query string
            k: Number of movies to return
            
        Returns:
            List of unique movies with their best matching chunks
        """
        # Get more chunks than movies needed
        chunks = self.retrieve(query, k * 3, min_similarity=0.1)
        
        # Group by movie and keep the best chunk per movie
        movie_dict = {}
        for chunk in chunks:
            movie_title = chunk['title']
            if (movie_title not in movie_dict or 
                chunk['similarity_score'] > movie_dict[movie_title]['similarity_score']):
                movie_dict[movie_title] = chunk
        
        # Sort by similarity and limit
        similar_movies = sorted(
            movie_dict.values(),
            key=lambda x: x['similarity_score'],
            reverse=True
        )[:k]
        
        return similar_movies
    
    def explain_retrieval(self, query: str, k: int = 3) -> Dict[str, Any]:
        """
        Retrieve results with detailed explanation.
        
        Args:
            query: User query string
            k: Number of results to retrieve
            
        Returns:
            Dictionary with results and explanation
        """
        results = self.retrieve(query, k)
        
        explanation = {
            'query': query,
            'method': 'Semantic similarity using embeddings',
            'embedding_model': self.embedder.provider_name,
            'total_results': len(results),
            'results': results
        }
        
        if results:
            avg_similarity = sum(r['similarity_score'] for r in results) / len(results)
            explanation['average_similarity'] = avg_similarity
            explanation['best_match'] = results[0]
            
            # Count movies
            unique_movies = len(set(r['title'] for r in results))
            explanation['unique_movies'] = unique_movies
        
        return explanation


def main():
    """Test the retriever."""
    from embedder import Embedder
    from data_processor import DataProcessor
    from vector_store import MovieVectorStore
    
    print("Testing Movie Retriever...")
    
    # Initialize components
    embedder = Embedder(provider="sentence-transformers", model_name="all-MiniLM-L6-v2")
    vector_store = MovieVectorStore(embedder.embedding_dimension)
    
    # Load and process test data
    processor = DataProcessor(chunk_size=300, overlap=50)
    df = processor.load_movie_data('../data/movie_plots_subset.csv')
    chunks = processor.process_movies(df)
    
    # Create embeddings and add to vector store
    embeddings = embedder.embed_chunks(chunks, batch_size=10)
    vector_store.add_movie_chunks(chunks, embeddings)
    
    # Initialize retriever
    retriever = MovieRetriever(embedder, vector_store)
    
    # Test queries
    test_queries = [
        "movies about artificial intelligence",
        "space exploration adventure",
        "crime boss family drama",
        "time travel science fiction"
    ]
    
    for query in test_queries:
        print(f"\n--- Query: '{query}' ---")
        results = retriever.retrieve(query, k=3)
        
        for i, result in enumerate(results):
            print(f"{i+1}. {result['title']} ({result['year']})")
            print(f"   Similarity: {result['similarity_score']:.3f}")
            print(f"   Genre: {result['genre']}")
            print(f"   Preview: {result['chunk_text'][:100]}...")
    
    # Test explanation
    print(f"\n--- Detailed Explanation ---")
    explanation = retriever.explain_retrieval("robot artificial intelligence", k=2)
    print(f"Query: {explanation['query']}")
    print(f"Method: {explanation['method']}")
    print(f"Results: {explanation['total_results']}")


if __name__ == "__main__":
    main()
