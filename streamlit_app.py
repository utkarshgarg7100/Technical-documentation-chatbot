"""Streamlit web interface for RAG chatbot."""

import streamlit as st
import os
import logging
from dotenv import load_dotenv
from src.ingestion import DocumentIngestion
from src.retrieval import DocumentRetrieval
from src.generation import ResponseGeneration

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
.source-box {
    background-color: #f0f2f6;
    padding: 10px;
    border-radius: 5px;
    margin: 5px 0;
    border-left: 4px solid #1f77b4;
}
.confidence-high { color: #28a745; }
.confidence-medium { color: #ffc107; }
.confidence-low { color: #dc3545; }
.confidence-error { color: #6c757d; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_rag_system():
    """Initialize and cache the RAG system components."""
    try:
        # Check environment
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            st.error("❌ GROQ_API_KEY not found in .env file")
            st.stop()
        
        # Initialize components
        ingestion = DocumentIngestion()
        retrieval = DocumentRetrieval()
        
        # Check if vector database exists
        vector_db_exists = retrieval.load_vectorstore()
        
        if vector_db_exists:
            info = retrieval.get_collection_info()
            doc_count = info.get("document_count", 0)
            
            if doc_count > 0:
                st.success(f"✅ Vector database loaded with {doc_count} documents")
            else:
                st.warning("⚠️ Vector database exists but is empty")
                return None, None, None
        else:
            # Try to process existing documents
            chunks = ingestion.process_documents()
            if chunks:
                success = retrieval.create_vectorstore(chunks)
                if success:
                    info = retrieval.get_collection_info()
                    st.success(f"✅ Vector database created with {info.get('document_count', 0)} chunks")
                else:
                    st.error("❌ Failed to create vector database")
                    return None, None, None
            else:
                st.warning("📄 No documents found. Please add PDF files to the documents/ folder or upload them below.")
                return None, None, None
        
        # Initialize generation system
        generation = ResponseGeneration()
        model_info = generation.get_model_info()
        st.success(f"✅ AI system ready - {model_info['model_name']} via {model_info['provider']}")
        
        return ingestion, retrieval, generation
        
    except Exception as e:
        st.error(f"❌ Error initializing RAG system: {str(e)}")
        return None, None, None


def display_sources(sources):
    """Display source documents in an expandable section."""
    if not sources:
        return
    
    with st.expander(f"📚 Sources ({len(sources)} documents)", expanded=False):
        for source in sources:
            rank = source.get("rank", "?")
            content = source.get("content", "")
            metadata = source.get("metadata", {})
            similarity_score = source.get("similarity_score")
            
            st.markdown(f"**[{rank}] {metadata.get('source', 'Unknown source')}**")
            
            if similarity_score is not None:
                st.markdown(f"*Similarity Score: {similarity_score:.3f}*")
            
            with st.container():
                st.markdown(f'<div class="source-box">{content}</div>', unsafe_allow_html=True)


def display_confidence(confidence):
    """Display confidence level with appropriate styling."""
    if not confidence:
        return
    
    confidence_colors = {
        "high": "confidence-high",
        "medium": "confidence-medium", 
        "low": "confidence-low",
        "error": "confidence-error"
    }
    
    confidence_emojis = {
        "high": "🟢",
        "medium": "🟡", 
        "low": "🔴",
        "error": "❌"
    }
    
    color_class = confidence_colors.get(confidence.lower(), "")
    emoji = confidence_emojis.get(confidence.lower(), "❓")
    
    st.markdown(f'{emoji} <span class="{color_class}">**Confidence: {confidence.upper()}**</span>', 
                unsafe_allow_html=True)


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🤖 RAG Chatbot")
    st.markdown("**Chat with your PDF documents using AI**")
    st.markdown("---")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "rag_initialized" not in st.session_state:
        st.session_state.rag_initialized = False
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # System status
        st.subheader("System Status")
        
        # Initialize RAG system
        if not st.session_state.rag_initialized:
            with st.spinner("Initializing RAG system..."):
                ingestion, retrieval, generation = initialize_rag_system()
                
                if generation:
                    st.session_state.generation = generation
                    st.session_state.retrieval = retrieval
                    st.session_state.ingestion = ingestion
                    st.session_state.rag_initialized = True
                else:
                    st.error("Failed to initialize RAG system")
        
        # Document management
        st.subheader("📄 Document Management")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type="pdf",
            accept_multiple_files=True,
            help="Upload PDF files to add to your knowledge base"
        )
        
        if st.button("Process Uploaded Documents", type="primary"):
            if uploaded_files and st.session_state.rag_initialized:
                # Save uploaded files
                os.makedirs("documents", exist_ok=True)
                
                with st.spinner("Processing documents..."):
                    try:
                        # Save files
                        for file in uploaded_files:
                            with open(f"documents/{file.name}", "wb") as f:
                                f.write(file.getbuffer())
                        
                        # Process documents
                        chunks = st.session_state.ingestion.process_documents()
                        
                        if chunks:
                            # Update vector database
                            success = st.session_state.retrieval.create_vectorstore(chunks)
                            
                            if success:
                                info = st.session_state.retrieval.get_collection_info()
                                st.success(f"✅ Processed {len(uploaded_files)} files! Database now has {info.get('document_count', 0)} chunks.")
                                
                                # Reinitialize generation system
                                st.session_state.generation = ResponseGeneration()
                            else:
                                st.error("❌ Failed to update vector database")
                        else:
                            st.error("❌ No content extracted from uploaded files")
                            
                    except Exception as e:
                        st.error(f"❌ Error processing documents: {str(e)}")
            elif not uploaded_files:
                st.warning("Please upload PDF files first.")
            else:
                st.error("RAG system not initialized.")
        
        # Clear chat history
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        
        # Model info
        if st.session_state.rag_initialized:
            st.subheader("🤖 Model Info")
            model_info = st.session_state.generation.get_model_info()
            st.info(f"**Model:** {model_info['model_name']}\n\n**Provider:** {model_info['provider']}")
    
    # Main chat interface
    if not st.session_state.rag_initialized:
        st.warning("⚠️ RAG system not initialized. Please check the sidebar for setup instructions.")
        return
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                # Display answer
                st.markdown(message["content"])
                
                # Display sources if available
                if "sources" in message:
                    display_sources(message["sources"])
                
                # Display confidence if available
                if "confidence" in message:
                    display_confidence(message["confidence"])
            else:
                st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    response_data = st.session_state.generation.answer_question(prompt)
                    
                    # Display answer
                    st.markdown(response_data["answer"])
                    
                    # Display sources
                    sources = response_data.get("sources", [])
                    if sources:
                        display_sources(sources)
                    
                    # Display confidence
                    confidence = response_data.get("confidence")
                    if confidence:
                        display_confidence(confidence)
                    
                    # Add assistant message to history
                    assistant_message = {
                        "role": "assistant",
                        "content": response_data["answer"],
                        "sources": sources,
                        "confidence": confidence
                    }
                    st.session_state.messages.append(assistant_message)
                    
                except Exception as e:
                    error_msg = f"❌ Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()