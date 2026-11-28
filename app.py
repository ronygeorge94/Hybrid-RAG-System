import streamlit as st
from src.rag_pipeline import list_cited_sources
from src.bootstrap import build_rag_chain

st.set_page_config(
    page_title="Enterprise IT RAG Assistant",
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
    """Build the RAG chain once and cache it."""
    try:
        return build_rag_chain()
    
    except Exception as e:
        st.error(f"Failed to initialize system: {str(e)}")
        return None

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103811.png", width=100)
    st.title("System Status")
    st.success("FAISS Vector Index: Connected")
    st.success("Hybrid Search: Active")
    
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("IT Knowledge Assistant")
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
                    cited_sources = list_cited_sources(answer, source_docs)
                    if cited_sources:
                        citation_text = "\n\n---\n**Sources:**\n" + "\n".join([f"- {s}" for s in cited_sources])

                    full_response = answer + citation_text
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                except Exception as e:
                    st.error(f"Error during generation: {e}")
            else:
                st.error("RAG Chain initialization failed. Check your configuration.")