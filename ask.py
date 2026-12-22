"""Usage: python ask.py "How is malaria treated?" """
import os
import sys

from data import load_docs
from rag import OpenAIEmbedder, Retriever, TfidfEmbedder, answer, chunk_docs

if len(sys.argv) != 2:
    sys.exit(__doc__)
embedder = OpenAIEmbedder() if os.getenv("OPENAI_API_KEY") else TfidfEmbedder()
retriever = Retriever(chunk_docs(load_docs(), 30, 8), embedder)
print(answer(sys.argv[1], retriever.search(sys.argv[1])))
