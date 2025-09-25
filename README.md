# Mini RAG System - Movie Plots

A lightweight Retrieval-Augmented Generation (RAG) system that answers questions about movie plots using semantic search and natural language generation.

## 🎬 Features

- **Semantic Search**: Find relevant movie plots using vector similarity
- **Structured Output**: JSON responses with answer, contexts, and reasoning
- **Flexible Providers**: Support for both local models and OpenAI
- **Efficient Storage**: FAISS vector store with persistence
- **CLI Interface**: Simple command-line interface for queries

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <your-repository-url>
cd mini-rag-system

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Basic Usage

**Option A: With OpenAI API Key (Recommended)**
```bash
# Set your OpenAI API key and run
export OPENAI_API_KEY="sk-your-api-key-here"
python main.py --query "movies about artificial intelligence"

# Or set it inline for a single command
OPENAI_API_KEY="sk-your-api-key-here" python main.py --query "movies about artificial intelligence" --pretty
```

**Option B: Without API Key (Free Alternative)**
```bash
# Use local template-based generator (no API key needed)
python main.py --query "movies about artificial intelligence" --generator_provider local

# Use HuggingFace Transformers (free, downloads model on first run)
python main.py --query "movies about artificial intelligence" --generator_provider huggingface
```

**Option C: Create .env file (Optional)**
```bash
# Create .env file with your API key
echo "OPENAI_API_KEY=sk-your-api-key-here" > .env
python main.py --query "movies about artificial intelligence"
```

### 3. Example Commands

```bash
# Basic query with OpenAI (requires API key)
python main.py --query "movies about artificial intelligence"

# Get more results with pretty output
python main.py --query "space adventure films" --top_k 5 --pretty

# Test without API key using local generator
python main.py --query "crime boss family drama" --generator_provider local

# Use HuggingFace Transformers (free alternative)
python main.py --query "sci-fi movies" --generator_provider huggingface
```

### 4. Quick Start (No API Key Required)

If you want to test the system immediately without setting up an API key:

```bash
# Test with local generator (works immediately)
python main.py --query "movies about artificial intelligence" --generator_provider local --pretty

# Test with HuggingFace (downloads model on first run)
python main.py --query "movies about artificial intelligence" --generator_provider huggingface --pretty
```

### 5. Example Output

```json
{
  "answer": "Movies featuring artificial intelligence themes include *2001: A Space Odyssey* and *The Matrix*. HAL 9000 becomes hostile in 2001, while The Matrix reveals reality as a computer simulation.",
  "contexts": [
    "Movie: 2001: A Space Odyssey\n\nThe ship's computer, HAL 9000, begins to malfunction and becomes hostile toward the crew...",
    "Movie: The Matrix\n\nComputer hacker Neo discovers that reality is actually a computer simulation called the Matrix..."
  ],
  "reasoning": "Based on analysis of movie plot segments, I found information about 2001: A Space Odyssey (1968) and The Matrix (1999)."
}
```

## 📋 Available Commands

### Query Processing
```bash
python main.py --query "your question about movies"
python main.py --query "movies with robots" --top_k 3 --min_similarity 0.2
```

### System Information
```bash
python main.py --info              # Show system statistics
python main.py --list_movies       # List all available movies
python main.py --setup             # Force reindexing (takes ~10 seconds)
```

### Configuration Options
```bash
python main.py --query "sci-fi movies" \
  --embedding_provider sentence-transformers \
  --generator_provider local \
  --pretty
```

## 🏗️ Architecture

The system consists of five main components:

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│ Data        │    │ Embedder     │    │ Vector      │
│ Processor   │───▶│              │───▶│ Store       │
│             │    │ (SentTransf/ │    │ (FAISS)     │
└─────────────┘    │  OpenAI)     │    └─────────────┘
                   └──────────────┘           │
                                              ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│ Generator   │◀───│ Retriever    │◀───│ Query       │
│ (Local/     │    │              │    │ Processing  │
│  OpenAI)    │    └──────────────┘    └─────────────┘
└─────────────┘
```

### Components

1. **DataProcessor**: Loads and chunks movie plot text (~300 words per chunk)
2. **Embedder**: Creates vector embeddings (384-dim sentence-transformers or 1536-dim OpenAI)
3. **VectorStore**: FAISS index for efficient similarity search
4. **Retriever**: Finds relevant chunks based on query similarity
5. **Generator**: Creates structured responses (template-based or LLM)

## 🎯 Dataset

The system uses a curated subset of 400 diverse movies including:
- **Sci-Fi**: 2001: A Space Odyssey, The Matrix, Star Wars, Jurassic Park
- **Crime**: The Godfather, Goodfellas, Pulp Fiction
- **Thriller**: Jaws, Silence of the Lambs, Rear Window, The Shining
- **Drama**: 12 Angry Men, One Flew Over the Cuckoo's Nest, Rain Man
- **Classic**: Casablanca, The Wizard of Oz, It's a Wonderful Life

Each movie includes detailed plot summaries with character development, themes, and story arcs.

## ⚙️ Configuration

### Embedding Providers

**Sentence Transformers (Default)**
- Model: `all-MiniLM-L6-v2` (384 dimensions)
- No API key required
- Fast local processing
- Good semantic understanding

**OpenAI**
- Model: `text-embedding-ada-002` (1536 dimensions)  
- Requires `OPENAI_API_KEY` environment variable
- Higher quality embeddings
- API costs apply

### Generation Providers

**OpenAI (Default)**
- Model: `gpt-3.5-turbo`
- Requires `OPENAI_API_KEY` environment variable
- High-quality natural language responses
- Excellent reasoning capabilities
- Perfect for production use

**HuggingFace Transformers**
- Model: `gpt2` (or other models)
- No API key required
- Local processing
- Good quality responses
- Free alternative to OpenAI

**Local Template-Based**
- Pattern-matching responses
- No API key required
- Instant generation
- Fallback option for demos

### Environment Variables

Create a `.env` file for API keys:
```bash
OPENAI_API_KEY=your_openai_api_key_here
```

## 📊 Performance

- **Setup Time**: ~24 seconds (first run with embeddings creation)
- **Query Time**: ~0.5 seconds (with loaded embeddings)
- **Index Size**: ~200KB (400 movies, 810 chunks, 384-dim embeddings)
- **Memory Usage**: ~150MB (loaded models)

## 🔧 Development

### Project Structure
```
mini-rag-system/
├── data/
│   └── movie_plots_subset.csv      # Movie dataset
├── src/
│   ├── data_processor.py           # Text chunking
│   ├── embedder.py                 # Vector embeddings  
│   ├── vector_store.py             # FAISS operations
│   ├── retriever.py                # Query processing
│   ├── generator.py                # Response generation
│   └── rag_pipeline.py             # Main orchestrator
├── main.py                         # CLI interface
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

### Running Tests
```bash
# Test individual components
cd src
python data_processor.py
python embedder.py
python vector_store.py
python retriever.py
python generator.py
python rag_pipeline.py
```

### Adding New Movies

1. Add entries to `data/movie_plots_subset.csv`
2. Run `python main.py --setup` to reindex
3. New movies will be available for queries

## 📈 Example Queries

Try these queries to explore the system:

**Genre-Based**
```bash
# With OpenAI (requires API key)
OPENAI_API_KEY="sk-your-key" python main.py --query "science fiction movies with space travel"

# Without API key (free alternatives)
python main.py --query "psychological thriller films" --generator_provider local
python main.py --query "crime family drama movies" --generator_provider huggingface
```

**Theme-Based** 
```bash
# Test AI movies query
python main.py --query "movies about artificial intelligence" --generator_provider local --pretty

# Test space themes
python main.py --query "films with time manipulation themes" --generator_provider huggingface
```

**Character-Based**
```bash
# Test character-based queries
python main.py --query "movies with complex anti-heroes" --generator_provider local
python main.py --query "films featuring father-son relationships" --generator_provider huggingface
```

## 🐛 Troubleshooting

**"No module named 'sentence_transformers'"**
```bash
pip install sentence-transformers
```

**"OPENAI_API_KEY not set"**
```bash
# Option 1: Set API key inline
OPENAI_API_KEY="sk-your-key" python main.py --query "your query"

# Option 2: Use free alternatives
python main.py --query "your query" --generator_provider local
python main.py --query "your query" --generator_provider huggingface
```

**Slow first query**
```bash
# The system creates embeddings on first run (~7 seconds)
# Subsequent queries are fast (~0.5 seconds)
```

**Empty results**
```bash
# Lower similarity threshold
python main.py --query "your query" --min_similarity 0.05
```

## 📝 License

MIT License - feel free to use this code for learning and development.

## 🙏 Acknowledgments

- **Dataset**: Wikipedia Movie Plots (curated subset)
- **Embeddings**: Sentence Transformers library
- **Vector Search**: Facebook FAISS
- **LLM**: OpenAI GPT models (optional)

---

Built as a demonstration of RAG (Retrieval-Augmented Generation) principles for movie plot analysis.
