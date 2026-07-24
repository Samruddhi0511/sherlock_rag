"""
Streamlit chat UI. Run with: streamlit run src/app.py
"""
import streamlit as st
from rag import answer_question

st.set_page_config(page_title="Sherlock Holmes RAG", page_icon="🕵️")
st.title("🕵️ Sherlock Holmes Q&A")
st.caption("RAG over the full public-domain canon — FAISS + cross-encoder reranking + LLM, with cited sources")

if "history" not in st.session_state:
    st.session_state.history = []

query = st.chat_input("Ask a question about any Sherlock Holmes novel or story...")

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander("Sources"):
            for s in turn["sources"]:
                st.write(f"- {s['source']} (chunk #{s['chunk_id']}, similarity {s['score']})")

if query:
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            result = answer_question(query)
        st.write(result["answer"])
        with st.expander("Sources"):
            for s in result["sources"]:
                st.write(f"- {s['source']} (chunk #{s['chunk_id']}, similarity {s['score']})")
    st.session_state.history.append(result)
