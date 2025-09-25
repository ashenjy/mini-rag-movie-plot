#!/usr/bin/env python3
"""
Main CLI interface for the Mini RAG System.

This is the entry point for the movie plot RAG system that allows users to
query the system and get structured JSON responses about movies.

Usage:
    python main.py --query "your question about movies" 
    python main.py --query "movies with AI" --top_k 5
    python main.py --setup  # Force reindexing
"""

import argparse
import json
import sys
import os
from typing import Dict, Any

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.rag_pipeline import RAGPipeline


def setup_argument_parser() -> argparse.ArgumentParser:
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Mini RAG System for Movie Plot Queries",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "movies about artificial intelligence"
  python main.py --query "space adventure films" --top_k 5
  python main.py --query "crime boss family drama" --min_similarity 0.2
  python main.py --setup  # Force rebuild of embeddings
  python main.py --info   # Show system information
        """
    )
    
    # Main query argument
    parser.add_argument(
        "--query", 
        type=str, 
        help="Query about movies to search for"
    )
    
    # Search parameters
    parser.add_argument(
        "--top_k", 
        type=int, 
        default=3,
        help="Number of movie chunks to retrieve (default: 3)"
    )
    
    parser.add_argument(
        "--min_similarity", 
        type=float, 
        default=0.1,
        help="Minimum similarity threshold (default: 0.1)"
    )
    
    # System operations
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Force setup and reindexing of the system"
    )
    
    parser.add_argument(
        "--info",
        action="store_true", 
        help="Show system information"
    )
    
    parser.add_argument(
        "--list_movies",
        action="store_true",
        help="List all available movies in the database"
    )
    
    # Configuration options
    parser.add_argument(
        "--embedding_provider",
        choices=["sentence-transformers", "openai"],
        default="sentence-transformers",
        help="Embedding provider (default: sentence-transformers)"
    )
    
    parser.add_argument(
        "--generator_provider", 
        choices=["openai", "huggingface", "local"],
        default="openai",
        help="Response generator provider (default: openai)"
    )
    
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/movie_plots_subset.csv",
        help="Path to movie dataset CSV file"
    )
    
    # Output options
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty print JSON output (default: compact)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true", 
        help="Enable verbose output"
    )
    
    return parser


def initialize_pipeline(args) -> RAGPipeline:
    """Initialize RAG pipeline with given arguments."""
    if args.verbose:
        print("Initializing RAG Pipeline...")
    
    pipeline = RAGPipeline(
        data_path=args.data_path,
        embedding_provider=args.embedding_provider,
        embedding_model="all-MiniLM-L6-v2",  # Default model
        generator_provider=args.generator_provider,
        chunk_size=300,
        chunk_overlap=50
    )
    
    return pipeline


def handle_query(pipeline: RAGPipeline, args) -> Dict[str, Any]:
    """Handle query processing."""
    if not args.query:
        raise ValueError("Query is required. Use --query 'your question'")
    
    if args.verbose:
        print(f"Processing query: {args.query}")
    
    # Process query
    result = pipeline.query(
        query=args.query,
        top_k=args.top_k,
        min_similarity=args.min_similarity
    )
    
    return result


def handle_system_info(pipeline: RAGPipeline) -> Dict[str, Any]:
    """Handle system information request."""
    info = pipeline.get_system_info()
    
    # Add additional runtime information
    info["available_providers"] = {
        "embeddings": ["sentence-transformers", "openai"],
        "generators": ["openai", "huggingface", "local"]
    }
    
    return info


def handle_list_movies(pipeline: RAGPipeline) -> Dict[str, Any]:
    """Handle listing available movies.""" 
    movies = pipeline.get_available_movies()
    
    return {
        "total_movies": len(movies),
        "movies": movies
    }


def print_output(data: Dict[str, Any], pretty: bool = False):
    """Print structured output as JSON."""
    if pretty:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(data, ensure_ascii=False))


def main():
    """Main entry point."""
    parser = setup_argument_parser()
    args = parser.parse_args()
    
    # Check for required arguments
    if not any([args.query, args.setup, args.info, args.list_movies]):
        parser.error("One of --query, --setup, --info, or --list_movies is required")
    
    try:
        # Initialize pipeline
        pipeline = initialize_pipeline(args)
        
        # Setup pipeline (this loads or creates embeddings)
        force_reindex = args.setup
        if not args.verbose:
            # Suppress setup output for clean JSON
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.setup(force_reindex=force_reindex)
        else:
            pipeline.setup(force_reindex=force_reindex)
        
        # Handle different commands
        if args.query:
            result = handle_query(pipeline, args)
            print_output(result, args.pretty)
        
        elif args.info:
            result = handle_system_info(pipeline)
            print_output(result, args.pretty)
        
        elif args.list_movies:
            result = handle_list_movies(pipeline)
            print_output(result, args.pretty)
        
        elif args.setup:
            result = {
                "message": "System setup complete",
                "status": "success",
                "info": pipeline.get_system_info()
            }
            print_output(result, args.pretty)
    
    except Exception as e:
        error_result = {
            "error": str(e),
            "status": "error"
        }
        print_output(error_result, args.pretty)
        sys.exit(1)


if __name__ == "__main__":
    main()
