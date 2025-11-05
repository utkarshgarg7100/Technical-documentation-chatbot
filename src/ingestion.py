"""Document loading and processing module."""

import os
import logging
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentIngestion:
    def __init__(self, documents_path: str = "./documents"):
        self.documents_path = documents_path
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100
        )
        logger.info("DocumentIngestion initialized")
    
    def load_documents(self) -> List:
        """Load PDF documents from the documents folder."""
        documents = []
        
        try:
            # Check if documents folder exists
            if not os.path.exists(self.documents_path):
                logger.error(f"Documents folder not found: {self.documents_path}")
                return documents
            
            # Get all PDF files
            pdf_files = [f for f in os.listdir(self.documents_path) if f.endswith('.pdf')]
            
            if not pdf_files:
                logger.warning(f"No PDF files found in {self.documents_path}")
                return documents
            
            logger.info(f"Found {len(pdf_files)} PDF files to process")
            
            # Load each PDF
            for filename in pdf_files:
                file_path = os.path.join(self.documents_path, filename)
                try:
                    logger.info(f"Loading PDF: {filename}")
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    documents.extend(docs)
                    logger.info(f"Successfully loaded {len(docs)} pages from {filename}")
                except Exception as e:
                    logger.error(f"Error loading {filename}: {str(e)}")
                    continue
            
            logger.info(f"Total documents loaded: {len(documents)}")
            return documents
            
        except Exception as e:
            logger.error(f"Error in load_documents: {str(e)}")
            return documents
    
    def split_documents(self, documents: List) -> List:
        """Split documents into chunks."""
        try:
            if not documents:
                logger.warning("No documents to split")
                return []
            
            logger.info(f"Splitting {len(documents)} documents into chunks")
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunks)} text chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}")
            return []
    
    def process_documents(self) -> List:
        """Complete document processing pipeline."""
        try:
            # Load documents
            documents = self.load_documents()
            if not documents:
                return []
            
            # Split into chunks
            chunks = self.split_documents(documents)
            return chunks
            
        except Exception as e:
            logger.error(f"Error in process_documents: {str(e)}")
            return []