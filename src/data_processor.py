"""
Data processor for loading and chunking movie plot data.

This module handles:
- Loading movie plots from CSV files
- Chunking long plot texts into manageable pieces
- Preserving movie metadata with each chunk
"""

import pandas as pd
from typing import List, Dict, Any
import re
from dataclasses import dataclass


@dataclass
class MovieChunk:
    """Represents a chunk of a movie plot with metadata."""
    title: str
    year: int
    genre: str
    director: str
    chunk_text: str
    chunk_index: int
    total_chunks: int


class DataProcessor:
    """Processes movie plot data for RAG system."""
    
    def __init__(self, chunk_size: int = 300, overlap: int = 50):
        """
        Initialize the data processor.
        
        Args:
            chunk_size: Target number of words per chunk
            overlap: Number of words to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def load_movie_data(self, file_path: str) -> pd.DataFrame:
        """
        Load movie data from CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            DataFrame containing movie data
        """
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} movies from {file_path}")
            return df
        except Exception as e:
            raise FileNotFoundError(f"Could not load movie data from {file_path}: {e}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if pd.isna(text):
            return ""
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove any problematic characters but keep punctuation
        text = re.sub(r'[^\w\s.,;:!?\'"-]', '', text)
        
        return text
    
    def chunk_text(self, text: str, movie_title: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            movie_title: Title to preserve context
            
        Returns:
            List of text chunks
        """
        words = text.split()
        
        # If text is shorter than chunk size, return as single chunk
        if len(words) <= self.chunk_size:
            return [f"Movie: {movie_title}\n\n{text}"]
        
        chunks = []
        start = 0
        
        while start < len(words):
            # Calculate end position for this chunk
            end = min(start + self.chunk_size, len(words))
            
            # Get chunk words
            chunk_words = words[start:end]
            
            # Create chunk with movie context
            chunk_text = f"Movie: {movie_title}\n\n{' '.join(chunk_words)}"
            chunks.append(chunk_text)
            
            # Move start position (with overlap)
            if end == len(words):
                break
            start = end - self.overlap
        
        return chunks
    
    def process_movies(self, df: pd.DataFrame) -> List[MovieChunk]:
        """
        Process all movies in the dataframe into chunks.
        
        Args:
            df: DataFrame containing movie data
            
        Returns:
            List of MovieChunk objects
        """
        all_chunks = []
        
        for idx, row in df.iterrows():
            # Extract movie information
            title = str(row['Title'])
            year = int(row['Release Year'])
            genre = str(row['Genre'])
            director = str(row['Director'])
            plot = str(row['Plot'])
            
            # Clean the plot text
            clean_plot = self.clean_text(plot)
            
            if not clean_plot:
                print(f"Warning: Empty plot for movie '{title}'")
                continue
            
            # Create chunks for this movie
            text_chunks = self.chunk_text(clean_plot, title)
            
            # Create MovieChunk objects
            for chunk_idx, chunk_text in enumerate(text_chunks):
                movie_chunk = MovieChunk(
                    title=title,
                    year=year,
                    genre=genre,
                    director=director,
                    chunk_text=chunk_text,
                    chunk_index=chunk_idx,
                    total_chunks=len(text_chunks)
                )
                all_chunks.append(movie_chunk)
        
        print(f"Created {len(all_chunks)} chunks from {len(df)} movies")
        return all_chunks
    
    def get_chunk_metadata(self, chunk: MovieChunk) -> Dict[str, Any]:
        """
        Extract metadata from a chunk for storage.
        
        Args:
            chunk: MovieChunk object
            
        Returns:
            Dictionary with metadata
        """
        return {
            'title': chunk.title,
            'year': chunk.year,
            'genre': chunk.genre,
            'director': chunk.director,
            'chunk_index': chunk.chunk_index,
            'total_chunks': chunk.total_chunks
        }


def main():
    """Test the data processor."""
    processor = DataProcessor(chunk_size=300, overlap=50)
    
    # Load test data
    df = processor.load_movie_data('../data/movie_plots_subset.csv')
    
    # Process movies
    chunks = processor.process_movies(df)
    
    # Show sample results
    print(f"\nFirst few chunks:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Movie: {chunk.title} ({chunk.year})")
        print(f"Chunk {chunk.chunk_index + 1} of {chunk.total_chunks}")
        print(f"Text preview: {chunk.chunk_text[:200]}...")


if __name__ == "__main__":
    main()
