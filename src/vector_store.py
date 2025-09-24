"""
Vector store implementation using FAISS for efficient similarity search.

This module provides functionality to store, index, and retrieve embeddings
using Facebook's FAISS library for approximate nearest neighbor search.
"""

import numpy as np
import faiss
import pickle
import os
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import asdict


class VectorStore:
    """FAISS-based vector store for storing and retrieving embeddings."""
    
    def __init__(self, dimension: int):
        """
        Initialize vector store with specified embedding dimension.
        
        Args:
            dimension: Dimension of the embedding vectors
        """
        self.dimension = dimension
        self.index = None
        self.metadata = []  # Store metadata for each vector
        self.is_trained = False
        
        # Create FAISS index (using L2 distance)
        self.index = faiss.IndexFlatL2(dimension)
        print(f"Initialized FAISS vector store with dimension {dimension}")
    
    def add_vectors(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """
        Add vectors and their metadata to the store.
        
        Args:
            embeddings: numpy array of shape (n_vectors, dimension)
            metadata: List of metadata dictionaries for each vector
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match store dimension {self.dimension}")
        
        if len(embeddings) != len(metadata):
            raise ValueError(f"Number of embeddings {len(embeddings)} doesn't match metadata {len(metadata)}")
        
        # Ensure embeddings are float32 for FAISS
        embeddings = embeddings.astype(np.float32)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store metadata
        self.metadata.extend(metadata)
        
        print(f"Added {len(embeddings)} vectors to the store. Total vectors: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[List[float], List[Dict[str, Any]]]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query vector of shape (dimension,)
            k: Number of nearest neighbors to return
            
        Returns:
            Tuple of (distances, metadata_list)
        """
        if self.index.ntotal == 0:
            return [], []
        
        # Reshape query if needed
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Ensure float32
        query_embedding = query_embedding.astype(np.float32)
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Get metadata for results
        result_metadata = []
        result_distances = []
        
        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata):  # Valid index
                result_metadata.append(self.metadata[idx])
                result_distances.append(float(distances[0][i]))
        
        return result_distances, result_metadata
    
    def save(self, filepath: str):
        """
        Save the vector store to disk.
        
        Args:
            filepath: Path to save the store (without extension)
        """
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.index")
        
        # Save metadata
        with open(f"{filepath}.metadata", 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'dimension': self.dimension
            }, f)
        
        print(f"Saved vector store to {filepath}")
    
    def load(self, filepath: str):
        """
        Load the vector store from disk.
        
        Args:
            filepath: Path to load the store from (without extension)
        """
        # Load FAISS index
        if not os.path.exists(f"{filepath}.index"):
            raise FileNotFoundError(f"Index file not found: {filepath}.index")
        
        self.index = faiss.read_index(f"{filepath}.index")
        
        # Load metadata
        if not os.path.exists(f"{filepath}.metadata"):
            raise FileNotFoundError(f"Metadata file not found: {filepath}.metadata")
        
        with open(f"{filepath}.metadata", 'rb') as f:
            data = pickle.load(f)
            self.metadata = data['metadata']
            loaded_dimension = data['dimension']
        
        if loaded_dimension != self.dimension:
            raise ValueError(f"Loaded dimension {loaded_dimension} doesn't match current dimension {self.dimension}")
        
        print(f"Loaded vector store from {filepath} with {len(self.metadata)} vectors")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with store statistics
        """
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'metadata_count': len(self.metadata)
        }


class MovieVectorStore(VectorStore):
    """Specialized vector store for movie chunks with additional utilities."""
    
    def add_movie_chunks(self, chunks, embeddings: np.ndarray):
        """
        Add movie chunks with their embeddings.
        
        Args:
            chunks: List of MovieChunk objects
            embeddings: Corresponding embeddings
        """
        # Convert chunks to metadata
        metadata = []
        for chunk in chunks:
            metadata.append({
                'title': chunk.title,
                'year': chunk.year,
                'genre': chunk.genre,
                'director': chunk.director,
                'chunk_text': chunk.chunk_text,
                'chunk_index': chunk.chunk_index,
                'total_chunks': chunk.total_chunks
            })
        
        self.add_vectors(embeddings, metadata)
    
    def search_movies(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for movie chunks and return formatted results.
        
        Args:
            query_embedding: Query embedding
            k: Number of results to return
            
        Returns:
            List of dictionaries with search results
        """
        distances, metadata = self.search(query_embedding, k)
        
        results = []
        for distance, meta in zip(distances, metadata):
            result = {
                'title': meta['title'],
                'year': meta['year'],
                'genre': meta['genre'],
                'director': meta['director'],
                'chunk_text': meta['chunk_text'],
                'similarity_score': 1.0 / (1.0 + distance),  # Convert distance to similarity
                'distance': distance
            }
            results.append(result)
        
        return results
    
    def get_unique_movies(self) -> List[Dict[str, Any]]:
        """
        Get list of unique movies in the store.
        
        Returns:
            List of unique movies with their metadata
        """
        unique_movies = {}
        
        for meta in self.metadata:
            title = meta['title']
            if title not in unique_movies:
                unique_movies[title] = {
                    'title': title,
                    'year': meta['year'],
                    'genre': meta['genre'],
                    'director': meta['director']
                }
        
        return list(unique_movies.values())


def main():
    """Test the vector store."""
    # Create test embeddings
    dimension = 384  # Match sentence transformer dimension
    n_vectors = 5
    
    # Generate random embeddings for testing
    embeddings = np.random.rand(n_vectors, dimension).astype(np.float32)
    
    # Create test metadata
    metadata = [
        {'title': f'Movie {i}', 'year': 2000 + i, 'text': f'This is chunk {i}'}
        for i in range(n_vectors)
    ]
    
    print("Testing VectorStore...")
    
    # Create and populate vector store
    store = VectorStore(dimension)
    store.add_vectors(embeddings, metadata)
    
    # Test search
    query = np.random.rand(dimension).astype(np.float32)
    distances, results = store.search(query, k=3)
    
    print(f"Search results:")
    for i, (distance, meta) in enumerate(zip(distances, results)):
        print(f"  {i+1}. {meta['title']} (distance: {distance:.4f})")
    
    # Test save/load
    store.save('test_store')
    
    # Create new store and load
    new_store = VectorStore(dimension)
    new_store.load('test_store')
    
    print(f"Loaded store stats: {new_store.get_stats()}")
    
    # Clean up test files
    import os
    if os.path.exists('test_store.index'):
        os.remove('test_store.index')
    if os.path.exists('test_store.metadata'):
        os.remove('test_store.metadata')
    
    print("Vector store test completed!")


if __name__ == "__main__":
    main()
