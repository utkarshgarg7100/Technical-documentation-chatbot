"""LLM response generation module."""

import os
import logging
from typing import Dict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from src.retrieval import DocumentRetrieval

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResponseGeneration:
    def __init__(self):
        # Load Groq API key
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            logger.error("GROQ_API_KEY not found in environment variables")
            raise ValueError("GROQ_API_KEY is required")
        
        # Initialize ChatGroq with llama-3.1-8b-instant
        self.llm = ChatGroq(
            groq_api_key=self.groq_api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0.1
        )
        
        # Initialize retrieval system
        self.retrieval = DocumentRetrieval()
        
        # Create prompt template
        self.prompt_template = """You are a helpful AI assistant. Use the following context to answer the question accurately and concisely.

Context:
{context}

Question: {question}

Instructions:
- Answer based only on the provided context
- If the context doesn't contain enough information, say so clearly
- Be specific and cite relevant parts of the context
- Keep your answer focused and relevant

Answer:"""
        
        logger.info("ResponseGeneration initialized with Groq llama-3.1-8b-instant")
    
    def generate_response(self, query: str) -> Dict:
        """Generate response using RAG pipeline with sources."""
        try:
            # Get relevant documents
            relevant_docs = self.retrieval.search_documents(query, k=3)
            
            if not relevant_docs:
                return {
                    "answer": "No documents available. Please ingest documents first.",
                    "sources": [],
                    "error": "No vector database found"
                }
            
            logger.info(f"Generating response for query: '{query}'")
            
            # Prepare context from retrieved documents
            context = "\n\n".join([doc["content"] for doc in relevant_docs])
            
            # Format prompt
            prompt = self.prompt_template.format(context=context, question=query)
            
            # Generate response using LLM
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            
            # Format sources
            sources = []
            for i, doc in enumerate(relevant_docs):
                sources.append({
                    "rank": i + 1,
                    "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                    "metadata": doc["metadata"],
                    "full_content": doc["content"]
                })
            
            logger.info(f"Generated response with {len(sources)} source documents")
            
            return {
                "answer": response.content,
                "sources": sources,
                "query": query,
                "model": "llama-3.1-8b-instant"
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                "answer": f"Error generating response: {str(e)}",
                "sources": [],
                "error": str(e)
            }
    
    def answer_question(self, question: str) -> Dict:
        """Answer question with detailed source information."""
        try:
            # First get relevant documents with scores
            relevant_docs = self.retrieval.search_with_scores(question, k=3)
            
            if not relevant_docs:
                return {
                    "answer": "No relevant documents found for your question.",
                    "sources": [],
                    "confidence": "low"
                }
            
            # Generate response using RAG
            response = self.generate_response(question)
            
            # Add similarity scores to sources if available
            if "sources" in response and relevant_docs:
                for i, source in enumerate(response["sources"]):
                    if i < len(relevant_docs):
                        source["similarity_score"] = relevant_docs[i].get("similarity_score")
            
            # Determine confidence based on similarity scores
            if relevant_docs and relevant_docs[0].get("similarity_score", 1.0) < 0.7:
                confidence = "high"
            elif relevant_docs and relevant_docs[0].get("similarity_score", 1.0) < 1.2:
                confidence = "medium"
            else:
                confidence = "low"
            
            response["confidence"] = confidence
            return response
            
        except Exception as e:
            logger.error(f"Error answering question: {str(e)}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "sources": [],
                "confidence": "error",
                "error": str(e)
            }
    
    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        return {
            "model_name": "llama-3.1-8b-instant",
            "provider": "Groq",
            "temperature": 0.1,
            "api_key_configured": bool(self.groq_api_key)
        }