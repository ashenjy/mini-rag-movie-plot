"""
RAG Pipeline - Main orchestrator for the Mini RAG System.

This module combines all components (data processor, embedder, vector store, 
retriever, and generator) into a cohesive RAG pipeline for movie plot queries.
"""

import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime

try:
    from .data_processor import DataProcessor
    from .embedder import Embedder
    from .vector_store import MovieVectorStore
    from .retriever import MovieRetriever
    from .generator import Generator
except ImportError:
    from data_processor import DataProcessor
    from embedder import Embedder
    from vector_store import MovieVectorStore
    from retriever import MovieRetriever
    from generator import Generator


class RAGPipeline:
    """Main RAG pipeline orchestrating all components."""
    
    def __init__(self, 
                 data_path: str = "data/movie_plots_subset.csv",
                 embedding_provider: str = "sentence-transformers",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 generator_provider: str = "openai",
                 chunk_size: int = 300,
                 chunk_overlap: int = 50,
                 vector_store_path: Optional[str] = None):
        """
        Initialize RAG pipeline with configuration.
        
        Args:
            data_path: Path to movie dataset CSV
            embedding_provider: "openai" or "sentence-transformers"  
            embedding_model: Model name for embeddings
            generator_provider: "openai" or "local"
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            vector_store_path: Path to save/load vector store
        """
        self.data_path = data_path
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.generator_provider = generator_provider
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store_path = vector_store_path or "models/movie_vector_store"
        
        # Initialize components
        self.data_processor = None
        self.embedder = None
        self.vector_store = None
        self.retriever = None
        self.generator = None
        
        # State
        self.is_setup = False
        self.setup_time = None
        self.total_chunks = 0
        
        print(f"Initialized RAG Pipeline:")
        print(f"  Data: {data_path}")
        print(f"  Embeddings: {embedding_provider} ({embedding_model})")
        print(f"  Generator: {generator_provider}")
        print(f"  Chunks: {chunk_size} words with {chunk_overlap} overlap")
    
    def setup(self, force_reindex: bool = False):
        """
        Setup the RAG pipeline by loading data and creating/loading indices.
        
        Args:
            force_reindex: Force recreation of embeddings even if saved version exists
        """
        print("\n=== Setting up RAG Pipeline ===")
        start_time = datetime.now()
        
        # 1. Initialize data processor
        print("1. Initializing data processor...")
        self.data_processor = DataProcessor(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap
        )
        
        # 2. Initialize embedder
        print("2. Initializing embedder...")
        embedder_kwargs = {}
        if self.embedding_provider == "sentence-transformers":
            embedder_kwargs["model_name"] = self.embedding_model
        elif self.embedding_provider == "openai":
            embedder_kwargs["model"] = self.embedding_model
        
        self.embedder = Embedder(
            provider=self.embedding_provider,
            **embedder_kwargs
        )
        
        # 3. Initialize vector store
        print("3. Initializing vector store...")
        self.vector_store = MovieVectorStore(self.embedder.embedding_dimension)
        
        # 4. Load or create embeddings
        if not force_reindex and self._vector_store_exists():
            print("4. Loading existing vector store...")
            self.vector_store.load(self.vector_store_path)
            self.total_chunks = self.vector_store.get_stats()['total_vectors']
        else:
            print("4. Creating new embeddings...")
            self._create_embeddings()
        
        # 5. Initialize retriever
        print("5. Initializing retriever...")
        self.retriever = MovieRetriever(self.embedder, self.vector_store)
        
        # 6. Initialize generator
        print("6. Initializing generator...")
        generator_kwargs = {}
        if self.generator_provider == "openai":
            generator_kwargs["model"] = "gpt-3.5-turbo"
        
        self.generator = Generator(
            provider=self.generator_provider,
            **generator_kwargs
        )
        
        # Mark as setup
        self.is_setup = True
        self.setup_time = datetime.now() - start_time
        
        print(f"\n✅ RAG Pipeline setup complete!")
        print(f"   Setup time: {self.setup_time.total_seconds():.2f} seconds")
        print(f"   Total chunks: {self.total_chunks}")
        print(f"   Ready for queries!")
    
    def _vector_store_exists(self) -> bool:
        """Check if vector store files exist."""
        return (os.path.exists(f"{self.vector_store_path}.index") and 
                os.path.exists(f"{self.vector_store_path}.metadata"))
    
    def _create_embeddings(self):
        """Create embeddings from scratch."""
        # Load and process data
        df = self.data_processor.load_movie_data(self.data_path)
        chunks = self.data_processor.process_movies(df)
        self.total_chunks = len(chunks)
        
        # Create embeddings
        embeddings = self.embedder.embed_chunks(chunks, batch_size=16)
        
        # Add to vector store
        self.vector_store.add_movie_chunks(chunks, embeddings)
        
        # Save vector store
        os.makedirs(os.path.dirname(self.vector_store_path), exist_ok=True)
        self.vector_store.save(self.vector_store_path)
    
    def query(self, query: str, top_k: int = 3, min_similarity: float = 0.1) -> Dict[str, Any]:
        """
        Process a query through the RAG pipeline.
        
        Args:
            query: User query string
            top_k: Number of context chunks to retrieve
            min_similarity: Minimum similarity threshold for retrieval
            
        Returns:
            Dictionary with structured response
        """
        if not self.is_setup:
            raise RuntimeError("Pipeline not setup. Call setup() first.")
        
        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        print(f"\n🔍 Processing query: '{query}'")
        
        # 1. Retrieve relevant contexts
        print(f"   Retrieving top {top_k} contexts...")
        contexts = self.retriever.retrieve(query, k=top_k, min_similarity=min_similarity)
        
        if not contexts:
            return {
                "query": query,
                "answer": "I couldn't find any relevant movie information to answer your question.",
                "contexts": [],
                "reasoning": "No matching movie plots were found in the database.",
                "metadata": {
                    "retrieved_contexts": 0,
                    "embedding_model": self.embedding_provider,
                    "generator_model": self.generator_provider
                }
            }
        
        print(f"   Found {len(contexts)} relevant contexts")
        
        # 2. Generate response
        print("   Generating response...")
        response = self.generator.generate(query, contexts)
        
        # 3. Add metadata
        response["query"] = query
        response["metadata"] = {
            "retrieved_contexts": len(contexts),
            "embedding_model": self.embedding_provider,
            "generator_model": self.generator_provider,
            "top_similarity_score": contexts[0]["similarity_score"] if contexts else 0.0,
            "unique_movies": len(set(ctx["title"] for ctx in contexts))
        }
        
        print("✅ Response generated successfully!")
        return response
    
    def batch_query(self, queries: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            queries: List of query strings
            **kwargs: Arguments passed to query method
            
        Returns:
            List of responses
        """
        print(f"\n📦 Processing {len(queries)} queries in batch...")
        
        results = []
        for i, query in enumerate(queries):
            print(f"\nQuery {i+1}/{len(queries)}: {query[:50]}...")
            result = self.query(query, **kwargs)
            results.append(result)
        
        print(f"✅ Batch processing complete: {len(results)} responses generated")
        return results
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get information about the RAG system.
        
        Returns:
            Dictionary with system information
        """
        info = {
            "setup_status": self.is_setup,
            "setup_time_seconds": self.setup_time.total_seconds() if self.setup_time else None,
            "data_path": self.data_path,
            "total_chunks": self.total_chunks,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedder.embedding_dimension if self.embedder else None,
            "generator_provider": self.generator_provider,
            "chunk_configuration": {
                "size": self.chunk_size,
                "overlap": self.chunk_overlap
            }
        }
        
        if self.vector_store:
            info["vector_store"] = self.vector_store.get_stats()
        
        return info
    
    def get_available_movies(self) -> List[Dict[str, Any]]:
        """
        Get list of all movies in the database.
        
        Returns:
            List of movie information
        """
        if not self.is_setup:
            raise RuntimeError("Pipeline not setup. Call setup() first.")
        
        return self.vector_store.get_unique_movies()


def main():
    """Test the RAG pipeline."""
    print("Testing RAG Pipeline...")
    
    # Initialize pipeline with local models (no API keys needed)
    pipeline = RAGPipeline(
        data_path="../data/movie_plots_subset.csv",
        embedding_provider="sentence-transformers",
        embedding_model="all-MiniLM-L6-v2",
        generator_provider="local",
        chunk_size=300,
        chunk_overlap=50
    )
    
    # Setup pipeline
    pipeline.setup()
    
    # Test queries
    test_queries = [
        "Tell me about movies with artificial intelligence",
        "What movies feature space exploration?", 
        "Movies about crime families",
        "Films with psychological themes"
    ]
    
    print(f"\n{'='*60}")
    print("TESTING QUERIES")
    print(f"{'='*60}")
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 40)
        
        result = pipeline.query(query, top_k=2)
        
        print(f"Answer: {result['answer']}")
        print(f"Retrieved {result['metadata']['retrieved_contexts']} contexts")
        print(f"From {result['metadata']['unique_movies']} unique movies")
        
        if result['contexts']:
            print(f"Top context preview: {result['contexts'][0][:100]}...")
    
    # Show system info
    print(f"\n{'='*60}")
    print("SYSTEM INFORMATION")
    print(f"{'='*60}")
    
    info = pipeline.get_system_info()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
