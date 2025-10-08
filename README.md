# Hybrid Search with Langchain and Pinecone

A demonstration of hybrid search combining dense vector embeddings and sparse BM25 retrieval using Langchain, Pinecone, and Hugging Face embeddings.

## Overview

This project implements a hybrid search system that combines:
- **Dense retrieval**: Using Hugging Face's `all-MiniLM-L6-v2` sentence transformer for semantic search
- **Sparse retrieval**: Using BM25 encoder for keyword-based search
- **Vector database**: Pinecone for efficient similarity search

Hybrid search provides better retrieval accuracy by leveraging both semantic understanding and exact keyword matching.

## Features

- Serverless Pinecone index creation
- Dense embeddings using Hugging Face sentence transformers
- Sparse embeddings using BM25 (TF-IDF based)
- Combined hybrid retrieval for improved search accuracy
- Simple text ingestion and querying

## Prerequisites

- Python 3.8+
- Pinecone account and API key
- Basic understanding of vector databases and embeddings

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd <repo-name>
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:
```
PINECONE_API_KEY=your_pinecone_api_key_here
```

## Project Structure

```
.
├── HybridSearch.ipynb      # Main Jupyter notebook with implementation
├── requirements.txt        # Python dependencies
├── bm25_values.json       # BM25 encoder fitted values (generated)
├── .env                   # Environment variables (not tracked)
└── README.md              # This file
```

## Usage

### Running the Notebook

Open and run `HybridSearch.ipynb` in Jupyter:

```bash
jupyter notebook HybridSearch.ipynb
```

### Key Components

**1. Initialize Pinecone Index**
```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("hybrid-search-langchain-pinecone")
```

**2. Set up Embeddings**
```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

**3. Configure BM25 Encoder**
```python
from pinecone_text.sparse import BM25Encoder

bm25encoder = BM25Encoder().default()
bm25encoder.fit(sentences)
```

**4. Create Hybrid Retriever**
```python
from langchain_community.retrievers import PineconeHybridSearchRetriever

retriever = PineconeHybridSearchRetriever(
    embeddings=embeddings,
    sparse_encoder=bm25encoder,
    index=index
)
```

**5. Add Documents and Query**
```python
retriever.add_texts([
    "In 2024, I visited US for my masters",
    "In 2025, I visited India for my close friend's wedding",
    "In 2023, I visited Himachal Pradesh (BE Trip)",
])

results = retriever.invoke("What country did I visit for the wedding?")
```

## How Hybrid Search Works

1. **Dense Vectors**: The sentence transformer converts text into 384-dimensional embeddings that capture semantic meaning
2. **Sparse Vectors**: BM25 creates sparse representations based on term frequency and inverse document frequency
3. **Combined Search**: Pinecone merges both signals using dot product similarity to return the most relevant results

This approach combines the best of both worlds:
- Semantic understanding from dense embeddings
- Exact keyword matching from sparse representations

## Configuration

### Pinecone Index Settings

- **Dimension**: 384 (matching `all-MiniLM-L6-v2` output)
- **Metric**: `dotproduct` (required for sparse vectors)
- **Cloud**: AWS
- **Region**: us-east-1

### BM25 Parameters

- **b**: 0.75 (length normalization)
- **k1**: 1.2 (term frequency saturation)
- **Preprocessing**: Lowercase, remove punctuation, remove stopwords, stemming

## Dependencies

- `langchain-community`: Langchain community integrations
- `langchain-huggingface`: Hugging Face embeddings for Langchain
- `sentence-transformers`: Pre-trained sentence embedding models
- `pinecone-text`: Pinecone text utilities including BM25
- `pinecone`: Pinecone vector database client
- `python-dotenv`: Environment variable management

## Notes

- The `all-MiniLM-L6-v2` model is publicly available and doesn't require a Hugging Face token
- First run will download the model and cache it locally (~90MB)
- BM25 encoder must be fitted on your corpus before use
- The fitted BM25 values are saved to `bm25_values.json` for reuse

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- [Langchain](https://python.langchain.com/) for the retrieval framework
- [Pinecone](https://www.pinecone.io/) for the vector database
- [Hugging Face](https://huggingface.co/) for the sentence transformer model