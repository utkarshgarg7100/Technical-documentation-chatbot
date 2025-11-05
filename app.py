"""Main RAG chatbot application."""

import os
import sys
import logging
from dotenv import load_dotenv
from src.ingestion import DocumentIngestion
from src.retrieval import DocumentRetrieval
from src.generation import ResponseGeneration

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def print_banner():
    """Print application banner."""
    print("\n" + "="*60)
    print("🤖 RAG CHATBOT - Chat with your PDF documents")
    print("="*60)
    print("Powered by Groq (llama3-8b-8192) + ChromaDB + Sentence Transformers")
    print("="*60)


def check_environment():
    """Check if required environment variables are set."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("❌ Error: GROQ_API_KEY not found in .env file")
        print("Please add your Groq API key to the .env file:")
        print("GROQ_API_KEY=your_api_key_here")
        return False
    
    print("✅ Environment variables configured")
    return True


def setup_vector_database():
    """Setup vector database by ingesting documents if needed."""
    print("\n📊 Checking vector database...")
    
    # Initialize components
    ingestion = DocumentIngestion()
    retrieval = DocumentRetrieval()
    
    # Check if vector database exists and has content
    vector_db_exists = retrieval.load_vectorstore()
    
    if vector_db_exists:
        info = retrieval.get_collection_info()
        doc_count = info.get("document_count", 0)
        
        if doc_count > 0:
            print(f"✅ Vector database found with {doc_count} documents")
            return retrieval
        else:
            print("⚠️  Vector database exists but is empty")
    
    # Need to create/populate vector database
    print("📄 Loading and processing documents...")
    
    # Process documents
    chunks = ingestion.process_documents()
    
    if not chunks:
        print("❌ No documents found or processed")
        print("Please add PDF files to the 'documents/' folder")
        return None
    
    print(f"📝 Created {len(chunks)} text chunks from documents")
    
    # Create vector database
    print("🔄 Creating vector database...")
    success = retrieval.create_vectorstore(chunks)
    
    if success:
        info = retrieval.get_collection_info()
        print(f"✅ Vector database created with {info.get('document_count', 0)} chunks")
        return retrieval
    else:
        print("❌ Failed to create vector database")
        return None


def display_response(response_data):
    """Display formatted response with sources."""
    print("\n" + "="*50)
    print("🤖 ANSWER:")
    print("-"*50)
    print(response_data["answer"])
    
    # Display sources if available
    sources = response_data.get("sources", [])
    if sources:
        print(f"\n📚 SOURCES ({len(sources)} documents):")
        print("-"*50)
        
        for source in sources:
            rank = source.get("rank", "?")
            content = source.get("content", "")
            metadata = source.get("metadata", {})
            similarity_score = source.get("similarity_score")
            
            print(f"\n[{rank}] {metadata.get('source', 'Unknown source')}")
            if similarity_score is not None:
                print(f"    Similarity: {similarity_score:.3f}")
            print(f"    Preview: {content}")
    
    # Display confidence if available
    confidence = response_data.get("confidence")
    if confidence:
        confidence_emoji = {"high": "🟢", "medium": "🟡", "low": "🔴", "error": "❌"}
        emoji = confidence_emoji.get(confidence, "❓")
        print(f"\n{emoji} Confidence: {confidence.upper()}")


def interactive_chat(generation):
    """Run interactive chat loop."""
    print("\n💬 CHAT MODE")
    print("-"*50)
    print("Ask questions about your documents")
    print("Commands: 'exit', 'quit', 'q' to quit | 'help' for help")
    print("-"*50)
    
    while True:
        try:
            # Get user input
            query = input("\n🧑 You: ").strip()
            
            # Handle commands
            if query.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if query.lower() == 'help':
                print("\n📖 HELP:")
                print("- Ask any question about your uploaded documents")
                print("- Type 'exit', 'quit', or 'q' to quit")
                print("- The AI will provide answers with source citations")
                continue
            
            if not query:
                print("Please enter a question or type 'help' for assistance.")
                continue
            
            # Generate response
            print("\n🤔 Thinking...")
            response_data = generation.answer_question(query)
            
            # Display response
            display_response(response_data)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            logger.error(f"Error in chat loop: {str(e)}")
            print(f"\n❌ Error: {str(e)}")


def main():
    """Main application entry point."""
    try:
        # Print banner
        print_banner()
        
        # Check environment
        if not check_environment():
            sys.exit(1)
        
        # Setup vector database
        retrieval = setup_vector_database()
        if not retrieval:
            print("\n❌ Failed to setup vector database. Exiting.")
            sys.exit(1)
        
        # Initialize generation system
        print("\n🚀 Initializing AI system...")
        try:
            generation = ResponseGeneration()
            model_info = generation.get_model_info()
            print(f"✅ AI system ready - {model_info['model_name']} via {model_info['provider']}")
        except Exception as e:
            print(f"❌ Failed to initialize AI system: {str(e)}")
            sys.exit(1)
        
        # Start interactive chat
        interactive_chat(generation)
        
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        print(f"\n❌ Application error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()