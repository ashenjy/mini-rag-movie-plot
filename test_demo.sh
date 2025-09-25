#!/bin/bash
# Demo script for Mini RAG System
# Shows different ways to run the system

echo "🎬 Mini RAG System Demo"
echo "======================="

echo ""
echo "1. Testing with Local Generator (No API Key Required)"
echo "----------------------------------------------------"
python main.py --query "movies about artificial intelligence" --generator_provider local --pretty

echo ""
echo "2. Testing with HuggingFace Transformers (Free Alternative)"
echo "-----------------------------------------------------------"
python main.py --query "space adventure films" --generator_provider huggingface --top_k 2

echo ""
echo "3. System Information"
echo "--------------------"
python main.py --info

echo ""
echo "4. Available Movies (Sample)"
echo "----------------------------"
python main.py --list_movies | head -20

echo ""
echo "✅ Demo Complete!"
echo ""
echo "To use with OpenAI API key:"
echo "OPENAI_API_KEY='sk-your-key' python main.py --query 'your question'"
