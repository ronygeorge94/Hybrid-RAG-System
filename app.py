import streamlit as st
import os
from src.config_loader import load_config
from src.embedding import get_embedding_model
from src.index import load_local_index
from src.llm import get_llm
from src.rag_pipeline import get_rag_chain, generate_answer
from src.retriever import get_retriever
from src.utils import load_prompt_text
from src.ingest import ingest_data
from src.chunking import chunk_documents

st.set_page_config(
    page_title="Enterprise IT RAG Assistant",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
    <style>
    .stChatMessage {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 15px;
    }

    .stChatMessage li {
        margin-bottom: 8px;
        line-height: 1.6;
    }

    .source-container {
        margin-top: 15px;
        padding-top: 10px;
        border-top: 1px dashed #cccccc;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }

    .source-tag {
        background-color: #e1ecf4;
        color: #39739d;
        border: 1px solid #7aa7c7;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-family: 'Courier New', Courier, monospace;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def initialize_rag_system():
    """Initialize RAG system with cached models and vector store."""
    try:
        config = load_config()
        embed_model = get_embedding_model(config.embedding.model_name)
        llm = get_llm(
            provider="openai",
            model_name=config.llm.model_name,
            temperature=config.llm.temperature
        )
        
        vdb_path = config.paths.vector_store_dir
        vector_db = load_local_index(vdb_path, embed_model)
        
        raw_docs = ingest_data(config.paths.raw_data_dir, config.ingestion.allowed_extensions)
        chunks = chunk_documents(
            raw_docs, 
            chunk_size=config.chunking.size, 
            chunk_overlap=config.chunking.overlap
        )
        
        retriever = get_retriever(vector_db, llm, chunks, k=3)
        prompt_template = load_prompt_text(config.paths.prompt_file)
        rag_chain = get_rag_chain(llm, retriever, prompt_template)
        
        return rag_chain
    
    except Exception as e:
        st.error(f"Failed to initialize system: {str(e)}")
        return None

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103811.png", width=100)
    st.title("System Status")
    st.success("FAISS Vector Index: Connected")
    st.success("Hybrid Search: Active")
    
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 IT Knowledge Assistant")
st.caption("AI-powered technical support based on your local documentation.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_query := st.chat_input("How can I help you today?"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        with st.spinner("Analyzing knowledge base..."):
            rag_chain = initialize_rag_system()
            
            if rag_chain:
                try:
                    result = rag_chain.invoke(user_query)
                    answer = result.get("answer", "I couldn't find an answer.")
                    source_docs = result.get("context", [])

                    citation_text = ""
                    if source_docs:
                        unique_sources = list(set([doc.metadata.get("source", "Unknown") for doc in source_docs]))
                        citation_text = "\n\n---\n**Sources:** " + ", ".join([f"`{s}`" for s in unique_sources])

                    full_response = answer + citation_text
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                except Exception as e:
                    st.error(f"Error during generation: {e}")
            else:
                st.error("RAG Chain initialization failed. Check your configuration.")