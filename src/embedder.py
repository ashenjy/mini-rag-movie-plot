"""
Embedder module for creating text embeddings.

This module supports both OpenAI embeddings and local sentence-transformers models
for converting text chunks into vector representations.
"""

import numpy as np
from typing import List, Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try importing OpenAI
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# Try importing sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class EmbeddingProvider:
    """Base class for embedding providers."""
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of texts into vectors.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        raise NotImplementedError
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query text.
        
        Args:
            query: Query text to embed
            
        Returns:
            numpy array of shape (embedding_dim,)
        """
        return self.embed_texts([query])[0]
    
    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        raise NotImplementedError


class OpenAIEmbedder(EmbeddingProvider):
    """OpenAI embedding provider using text-embedding-ada-002."""
    
    def __init__(self, model: str = "text-embedding-ada-002"):
        """
        Initialize OpenAI embedder.
        
        Args:
            model: OpenAI embedding model name
        """
        if not HAS_OPENAI:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed texts using OpenAI API."""
        try:
            # Clean texts - remove empty strings
            clean_texts = [text.strip() for text in texts if text.strip()]
            
            if not clean_texts:
                raise ValueError("No valid texts to embed")
            
            # Create embeddings
            response = self.client.embeddings.create(
                input=clean_texts,
                model=self.model
            )
            
            # Extract embeddings
            embeddings = []
            for item in response.data:
                embeddings.append(item.embedding)
            
            return np.array(embeddings)
        
        except Exception as e:
            raise RuntimeError(f"Failed to create embeddings: {e}")
    
    @property
    def embedding_dimension(self) -> int:
        """OpenAI ada-002 has 1536 dimensions."""
        return 1536


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Sentence transformers embedding provider."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize sentence transformer embedder.
        
        Args:
            model_name: Hugging Face model name
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers package not installed. Install with: pip install sentence-transformers")
        
        self.model_name = model_name
        print(f"Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed texts using sentence transformers."""
        try:
            # Clean texts
            clean_texts = [text.strip() for text in texts if text.strip()]
            
            if not clean_texts:
                raise ValueError("No valid texts to embed")
            
            # Create embeddings
            embeddings = self.model.encode(clean_texts)
            return embeddings
        
        except Exception as e:
            raise RuntimeError(f"Failed to create embeddings: {e}")
    
    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension from model."""
        return self.model.get_sentence_embedding_dimension()


class Embedder:
    """Main embedder class that handles different embedding providers."""
    
    def __init__(self, provider: str = "sentence-transformers", **kwargs):
        """
        Initialize embedder with specified provider.
        
        Args:
            provider: Either "openai" or "sentence-transformers"
            **kwargs: Additional arguments for the provider
        """
        self.provider_name = provider
        
        if provider == "openai":
            self.provider = OpenAIEmbedder(**kwargs)
        elif provider == "sentence-transformers":
            self.provider = SentenceTransformerEmbedder(**kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'sentence-transformers'")
        
        print(f"Initialized embedder with provider: {provider}")
        print(f"Embedding dimension: {self.provider.embedding_dimension}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts."""
        return self.provider.embed_texts(texts)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query text."""
        return self.provider.embed_query(query)
    
    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.provider.embedding_dimension
    
    def embed_chunks(self, chunks, batch_size: int = 32) -> np.ndarray:
        """
        Embed MovieChunk objects in batches.
        
        Args:
            chunks: List of MovieChunk objects
            batch_size: Number of chunks to process at once
            
        Returns:
            numpy array of embeddings
        """
        all_embeddings = []
        
        print(f"Embedding {len(chunks)} chunks in batches of {batch_size}")
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_texts = [chunk.chunk_text for chunk in batch]
            
            print(f"Processing batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
            
            batch_embeddings = self.embed_texts(batch_texts)
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        embeddings = np.vstack(all_embeddings)
        print(f"Created embeddings with shape: {embeddings.shape}")
        
        return embeddings


def main():
    """Test the embedder."""
    # Test with sentence transformers (doesn't require API key)
    embedder = Embedder(provider="sentence-transformers", model_name="all-MiniLM-L6-v2")
    
    # Test texts
    test_texts = [
        "This is a test sentence.",
        "Here's another test sentence with different content.",
        "Movie plots contain interesting stories."
    ]
    
    print("\nTesting text embedding...")
    embeddings = embedder.embed_texts(test_texts)
    print(f"Created {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
    
    # Test query embedding
    query = "What is a good movie?"
    query_embedding = embedder.embed_query(query)
    print(f"Query embedding shape: {query_embedding.shape}")
    
    # Test cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity([query_embedding], embeddings)[0]
    print(f"Similarities: {similarities}")


if __name__ == "__main__":
    main()
