# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows you to chat with your PDF documents using OpenAI's language models.

## Features

- PDF document ingestion and processing
- Vector database storage with ChromaDB
- Semantic search and retrieval
- OpenAI-powered response generation
- Command-line and web interfaces

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   - Copy `.env` file and add your OpenAI API key
   - Get your API key from: https://platform.openai.com/api-keys

3. **Add documents:**
   - Place PDF files in the `documents/` folder

## Usage

### Command Line Interface
```bash
python app.py
```

### Web Interface
```bash
streamlit run streamlit_app.py
```

## Project Structure

```
├── documents/          # PDF documents
├── vector_db/          # ChromaDB vector storage
├── src/
│   ├── ingestion.py    # Document loading and processing
│   ├── retrieval.py    # Search and retrieval logic
│   └── generation.py   # LLM response generation
├── app.py             # CLI application
├── streamlit_app.py   # Web interface
├── requirements.txt   # Dependencies
├── .env              # Environment variables
└── README.md         # This file
```

## How It Works

1. **Ingestion**: PDFs are loaded, split into chunks, and embedded
2. **Storage**: Embeddings are stored in ChromaDB vector database
3. **Retrieval**: User queries find relevant document chunks
4. **Generation**: OpenAI generates responses using retrieved context

## Configuration

- Modify chunk size and overlap in `src/ingestion.py`
- Adjust retrieval parameters in `src/retrieval.py`
- Customize prompts in `src/generation.py`