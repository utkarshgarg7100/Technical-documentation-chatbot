"""Document retrieval and search logic."""

import os
import logging
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentRetrieval:
    def __init__(self, vector_db_path: Optional[str] = None):
        # Use environment variable or default path
        self.vector_db_path = vector_db_path or os.getenv("VECTOR_DB_PATH", "./vector_db")
        
        # Initialize embeddings with sentence-transformers
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        self.vectorstore = None
        logger.info(f"DocumentRetrieval initialized with path: {self.vector_db_path}")
    
    def create_vectorstore(self, documents: List) -> bool:
        """Create and persist vector database from documents."""
        try:
            if not documents:
                logger.warning("No documents provided to create vectorstore")
                return False
            
            logger.info(f"Creating vectorstore with {len(documents)} documents")
            
            # Create vector database
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.vector_db_path
            )
            
            # Persist to disk
            self.vectorstore.persist()
            logger.info(f"Vectorstore created and persisted to {self.vector_db_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating vectorstore: {str(e)}")
            return False
    
    def load_vectorstore(self) -> bool:
        """Load existing vector database."""
        try:
            if not os.path.exists(self.vector_db_path):
                logger.warning(f"Vector database path does not exist: {self.vector_db_path}")
                return False
            
            self.vectorstore = Chroma(
                persist_directory=self.vector_db_path,
                embedding_function=self.embeddings
            )
            
            logger.info("Vectorstore loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading vectorstore: {str(e)}")
            return False
    
    def search_documents(self, query: str, k: int = 3) -> List[Dict]:
        """Search for relevant documents using similarity search."""
        try:
            if not self.vectorstore:
                logger.warning("Vectorstore not loaded. Attempting to load...")
                if not self.load_vectorstore():
                    logger.error("Failed to load vectorstore")
                    return []
            
            logger.info(f"Searching for query: '{query}' (top {k} results)")
            
            # Perform similarity search
            docs = self.vectorstore.similarity_search(query, k=k)
            
            # Format results
            results = []
            for i, doc in enumerate(docs):
                results.append({
                    "rank": i + 1,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": getattr(doc, 'score', None)
                })
            
            logger.info(f"Found {len(results)} relevant documents")
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []
    
    def search_with_scores(self, query: str, k: int = 3) -> List[Dict]:
        """Search for relevant documents with similarity scores."""
        try:
            if not self.vectorstore:
                if not self.load_vectorstore():
                    return []
            
            logger.info(f"Searching with scores for query: '{query}' (top {k} results)")
            
            # Perform similarity search with scores
            docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            
            # Format results with scores
            results = []
            for i, (doc, score) in enumerate(docs_with_scores):
                results.append({
                    "rank": i + 1,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": score
                })
            
            logger.info(f"Found {len(results)} relevant documents with scores")
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents with scores: {str(e)}")
            return []
    
    def get_retriever(self, k: int = 3):
        """Get retriever for use in chains."""
        try:
            if not self.vectorstore:
                if not self.load_vectorstore():
                    return None
            
            return self.vectorstore.as_retriever(search_kwargs={"k": k})
            
        except Exception as e:
            logger.error(f"Error getting retriever: {str(e)}")
            return None
    
    def get_collection_info(self) -> Dict:
        """Get information about the vector database collection."""
        try:
            if not self.vectorstore:
                if not self.load_vectorstore():
                    return {}
            
            # Get collection info
            collection = self.vectorstore._collection
            count = collection.count()
            
            return {
                "document_count": count,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "vector_db_path": self.vector_db_path
            }
            
        except Exception as e:
            logger.error(f"Error getting collection info: {str(e)}")
            return {}