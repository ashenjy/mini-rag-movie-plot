#!/bin/bash
# Demo script for Mini RAG System
# Shows how to run the system with OpenAI

echo "🎬 Mini RAG System Demo"
echo "======================="

echo ""
echo "1. System Information"
echo "--------------------"
python main.py --info

echo ""
echo "2. Available Movies (Sample)"
echo "----------------------------"
python main.py --list_movies | head -20

echo ""
echo "3. Example Query (Requires OpenAI API Key)"
echo "------------------------------------------"
echo "To run a query, use:"
echo "OPENAI_API_KEY='sk-your-key' python main.py --query 'movies about AI' --pretty"

echo ""
echo "✅ Demo Complete!"
echo ""
echo "Set your OpenAI API key and try:"
echo "OPENAI_API_KEY='sk-your-key' python main.py --query 'movies about artificial intelligence' --pretty"
