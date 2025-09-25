"""
Generator module for LLM-based response generation.

This module handles generating structured responses using retrieved context
and supports OpenAI, HuggingFace Transformers, and local language models.
"""

import json
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try importing OpenAI
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# Try importing HuggingFace transformers
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class ResponseGenerator:
    """Base class for response generation."""
    
    def generate_response(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate a structured response based on query and contexts.
        
        Args:
            query: User query
            contexts: List of retrieved context chunks
            
        Returns:
            Dictionary with answer, contexts, and reasoning
        """
        raise NotImplementedError


class OpenAIGenerator(ResponseGenerator):
    """OpenAI-based response generator."""
    
    def __init__(self, model: str = "gpt-3.5-turbo", temperature: float = 0.7, max_tokens: int = 500):
        """
        Initialize OpenAI generator.
        
        Args:
            model: OpenAI model to use
            temperature: Generation temperature
            max_tokens: Maximum tokens in response
        """
        if not HAS_OPENAI:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        print(f"Initialized OpenAI generator with model: {model}")
    
    def create_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Create a structured prompt for the LLM."""
        
        # Format contexts
        context_text = ""
        for i, context in enumerate(contexts):
            context_text += f"\nContext {i+1}:\n"
            context_text += f"Movie: {context['title']} ({context['year']})\n"
            context_text += f"Genre: {context['genre']}\n"
            context_text += f"Director: {context['director']}\n"
            context_text += f"Plot: {context['chunk_text']}\n"
            context_text += f"Similarity Score: {context['similarity_score']:.3f}\n"
        
        prompt = f"""You are a movie expert assistant. Answer the user's question using the provided movie plot information. 
Be specific and reference the movies by name when relevant.

User Question: {query}

Movie Plot Information:{context_text}

Please provide a response in the following JSON format:
{{
    "answer": "A natural language answer to the question",
    "contexts": ["Brief excerpts from the most relevant plot information"],
    "reasoning": "Short explanation of how you formed the answer"
}}

Make sure your answer is accurate, helpful, and directly addresses the user's question."""
        
        return prompt
    
    def generate_response(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate response using OpenAI API."""
        if not contexts:
            return {
                "answer": "I couldn't find any relevant movie information to answer your question.",
                "contexts": [],
                "reasoning": "No matching movie plots were found in the database."
            }
        
        try:
            prompt = self.create_prompt(query, contexts)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful movie expert assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            # Parse JSON response
            response_text = response.choices[0].message.content.strip()
            
            # Try to extract JSON from response
            try:
                # Find JSON in the response
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                
                if start_idx >= 0 and end_idx > start_idx:
                    json_text = response_text[start_idx:end_idx]
                    result = json.loads(json_text)
                    
                    # Validate required fields
                    if all(key in result for key in ['answer', 'contexts', 'reasoning']):
                        return result
            
            except json.JSONDecodeError:
                pass
            
            # Fallback if JSON parsing fails
            return {
                "answer": response_text,
                "contexts": [context['chunk_text'][:200] + "..." for context in contexts[:2]],
                "reasoning": "Generated response using movie plot information."
            }
        
        except Exception as e:
            return {
                "answer": f"I encountered an error while generating the response: {str(e)}",
                "contexts": [],
                "reasoning": "Error occurred during response generation."
            }


class HuggingFaceGenerator(ResponseGenerator):
    """HuggingFace transformers-based response generator."""
    
    def __init__(self, model_name: str = "gpt2", max_length: int = 512):
        """
        Initialize HuggingFace generator.
        
        Args:
            model_name: HuggingFace model name
            max_length: Maximum response length
        """
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers package not installed. Install with: pip install transformers")
        
        self.model_name = model_name
        self.max_length = max_length
        
        print(f"Loading HuggingFace model: {model_name}")
        self.generator = pipeline(
            "text-generation", 
            model=model_name,
            max_length=max_length,
            do_sample=True,
            temperature=0.7
        )
        print(f"Initialized HuggingFace generator with model: {model_name}")
    
    def create_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Create a structured prompt for the LLM."""
        
        # Format contexts
        context_text = ""
        for i, context in enumerate(contexts):
            context_text += f"\nContext {i+1}:\n"
            context_text += f"Movie: {context['title']} ({context['year']})\n"
            context_text += f"Plot: {context['chunk_text'][:200]}...\n"
        
        prompt = f"""You are a movie expert. Answer the user's question using the movie plot information provided.

Question: {query}

Movie Information:{context_text}

Provide a JSON response with:
- "answer": A helpful answer about the movies
- "contexts": Relevant plot excerpts used
- "reasoning": Brief explanation

JSON Response:"""
        
        return prompt
    
    def generate_response(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate response using HuggingFace transformers."""
        if not contexts:
            return {
                "answer": "I couldn't find any relevant movie information to answer your question.",
                "contexts": [],
                "reasoning": "No matching movie plots were found in the database."
            }
        
        try:
            prompt = self.create_prompt(query, contexts)
            
            # Generate response
            response = self.generator(prompt, max_new_tokens=200, pad_token_id=50256)[0]
            response_text = response['generated_text'][len(prompt):].strip()
            
            # Try to extract JSON from response
            try:
                # Find JSON in the response
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                
                if start_idx >= 0 and end_idx > start_idx:
                    json_text = response_text[start_idx:end_idx]
                    result = json.loads(json_text)
                    
                    # Validate required fields
                    if all(key in result for key in ['answer', 'contexts', 'reasoning']):
                        return result
            
            except (json.JSONDecodeError, ValueError):
                pass
            
            # Fallback if JSON parsing fails - create structured response
            best_match = contexts[0]
            return {
                "answer": f"Based on the movie plots, I found relevant information about *{best_match['title']}* ({best_match['year']}). {response_text[:150]}...",
                "contexts": [context['chunk_text'][:200] + "..." for context in contexts[:2]],
                "reasoning": f"Used HuggingFace {self.model_name} to analyze {len(contexts)} movie plot segments."
            }
        
        except Exception as e:
            return {
                "answer": f"I encountered an error while generating the response: {str(e)}",
                "contexts": [],
                "reasoning": "Error occurred during HuggingFace response generation."
            }


class LocalGenerator(ResponseGenerator):
    """Simple template-based generator for cases without LLM access."""
    
    def __init__(self):
        """Initialize local generator."""
        print("Initialized local template-based generator")
    
    def generate_response(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate response using template-based approach."""
        if not contexts:
            return {
                "answer": "I couldn't find any relevant movie information to answer your question.",
                "contexts": [],
                "reasoning": "No matching movie plots were found in the database."
            }
        
        # Extract information from contexts
        movies = []
        context_snippets = []
        
        for context in contexts:
            movie_info = f"{context['title']} ({context['year']})"
            if movie_info not in movies:
                movies.append(movie_info)
            
            # Extract relevant snippet
            snippet = context['chunk_text'][:200] + "..."
            context_snippets.append(snippet)
        
        # Generate answer based on query type
        answer = self._generate_answer(query, contexts, movies)
        
        return {
            "answer": answer,
            "contexts": context_snippets[:3],  # Limit to top 3
            "reasoning": f"Based on analysis of {len(contexts)} movie plot segments, I found information about {', '.join(movies[:3])}."
        }
    
    def _generate_answer(self, query: str, contexts: List[Dict[str, Any]], movies: List[str]) -> str:
        """Generate answer based on query patterns."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['who', 'character', 'cast', 'actor']):
            # Character/cast related questions
            return f"Based on the movie plots, I found information in {', '.join(movies[:2])}. The plots describe various characters and their roles in these films."
        
        elif any(word in query_lower for word in ['what happens', 'plot', 'story']):
            # Plot-related questions
            best_match = contexts[0]
            return f"The movie *{best_match['title']}* features a plot where {best_match['chunk_text'][:150]}..."
        
        elif any(word in query_lower for word in ['ai', 'robot', 'artificial intelligence', 'computer']):
            # AI-related questions
            ai_movies = []
            for context in contexts:
                if any(word in context['chunk_text'].lower() for word in ['ai', 'robot', 'computer', 'artificial']):
                    ai_movies.append(context['title'])
            
            if ai_movies:
                return f"Movies featuring artificial intelligence themes include *{ai_movies[0]}*. {contexts[0]['chunk_text'][:150]}..."
            
        elif any(word in query_lower for word in ['space', 'sci-fi', 'science fiction']):
            # Sci-fi related questions
            sci_fi_movies = [ctx['title'] for ctx in contexts if 'sci-fi' in ctx['genre'].lower()]
            if sci_fi_movies:
                return f"Science fiction movies in the database include *{sci_fi_movies[0]}*. The plot involves space exploration and futuristic themes."
        
        elif any(word in query_lower for word in ['crime', 'mafia', 'gangster']):
            # Crime-related questions
            crime_movies = [ctx['title'] for ctx in contexts if 'crime' in ctx['genre'].lower()]
            if crime_movies:
                return f"Crime movies include *{crime_movies[0]}*. The story involves organized crime and complex character relationships."
        
        # Generic response
        best_match = contexts[0]
        return f"I found relevant information in *{best_match['title']}* ({best_match['year']}). {best_match['chunk_text'][:200]}..."


class Generator:
    """Main generator class that handles different response providers."""
    
    def __init__(self, provider: str = "local", **kwargs):
        """
        Initialize generator with specified provider.
        
        Args:
            provider: Either "openai", "huggingface", or "local"
            **kwargs: Additional arguments for the provider
        """
        self.provider_name = provider
        
        if provider == "openai":
            self.provider = OpenAIGenerator(**kwargs)
        elif provider == "huggingface":
            self.provider = HuggingFaceGenerator(**kwargs)
        elif provider == "local":
            self.provider = LocalGenerator(**kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'huggingface', or 'local'")
        
        print(f"Initialized generator with provider: {provider}")
    
    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate response using the configured provider."""
        return self.provider.generate_response(query, contexts)


def main():
    """Test the generator."""
    # Test with local generator (doesn't require API key)
    generator = Generator(provider="local")
    
    # Test contexts
    test_contexts = [
        {
            'title': '2001: A Space Odyssey',
            'year': 1968,
            'genre': 'sci-fi',
            'director': 'Stanley Kubrick',
            'chunk_text': 'At the dawn of humanity, a tribe of hominids encounters a mysterious black monolith that appears to advance their evolution. The ship\'s computer, HAL 9000, begins to malfunction and becomes hostile toward the crew.',
            'similarity_score': 0.85
        },
        {
            'title': 'The Matrix',
            'year': 1999,
            'genre': 'sci-fi action',
            'director': 'The Wachowskis',
            'chunk_text': 'Computer hacker Neo is contacted by the mysterious Morpheus, who reveals that reality as Neo knows it is actually a computer simulation called the Matrix.',
            'similarity_score': 0.78
        }
    ]
    
    # Test query
    query = "Tell me about movies with artificial intelligence"
    
    print(f"Testing generator with query: '{query}'")
    
    result = generator.generate(query, test_contexts)
    
    print("\nGenerated Response:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
