import streamlit as st
import os
import time
import numpy as np
from universal import (
    make_chunks, build_index, 
    load_qa_model, answer_question
)

# Set Page Config
st.set_page_config(
    page_title="Universal Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .stApp { background-color: #f8f9fa; }
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    </style>
""", unsafe_allow_html=True)

# Helper function to handle file uploads
def process_uploaded_file(uploaded_file):
    if uploaded_file is not None:
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")
    return None

# --- SIDEBAR: Configuration & Upload ---
with st.sidebar:
    st.title("⚙️ Setup")
    uploaded_file = st.file_uploader("Upload your document (.txt)", type=("txt"))
    
    st.divider()
    st.subheader("Fine-Tuning")
    chunk_size = st.slider("Chunk Size (words)", 50, 300, 150)
    overlap_size = st.slider("Overlap (words)", 0, 100, 50)
    
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index = None

# --- MAIN UI ---
st.title("🤖 Universal Q&A Chatbot")
st.info("Upload a text file in the sidebar to start querying its contents.")

if uploaded_file:
    # Build index if file is new or parameters changed
    file_id = f"{uploaded_file.name}_{chunk_size}_{overlap_size}"
    
    if st.session_state.get("current_file_id") != file_id:
        with st.status("Indexing your document...", expanded=True) as status:
            st.write("Extracting text...")
            text = process_uploaded_file(uploaded_file)
            
            st.write("Creating semantic chunks...")
            chunks = make_chunks(text, chunk_words=chunk_size, overlap_words=overlap_size)
            
            st.write("Loading AI models (this may take a minute)...")
            model, embeddings = build_index(chunks)
            load_qa_model()
            
            st.session_state.index = {
                "model": model, "embeddings": embeddings, "chunks": chunks
            }
            st.session_state.current_file_id = file_id
            status.update(label="Document Ready!", state="complete", expanded=False)
            st.success(f"Successfully indexed {len(chunks)} chunks from {uploaded_file.name}")

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "confidence" in message:
                st.caption(f"Confidence: {message['confidence']}%")

    # Chat Input
    if prompt := st.chat_input("Ask me anything about the document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing text..."):
                idx = st.session_state.index
                result = answer_question(
                    prompt, idx["model"], idx["embeddings"], idx["chunks"]
                )
                
                response = result["answer"]
                conf = result["confidence"]
                note = result["note"]
                
                full_response = f"{response}\n\n_{note}_" if note else response
                st.markdown(full_response)
                st.caption(f"Match Confidence: {conf}%")
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response,
                    "confidence": conf
                })
else:
    st.warning("👈 Please upload a .txt file in the sidebar to begin.")