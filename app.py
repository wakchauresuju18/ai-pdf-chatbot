import streamlit as st
from dotenv import load_dotenv
from rag import load_pdf, chunk_pages, VectorStore, answer

load_dotenv()
st.set_page_config(page_title="AI PDF Chatbot", page_icon="📄")
st.title("📄 AI PDF Chatbot (RAG)")

with st.sidebar:
    pdf = st.file_uploader("Upload a PDF", type="pdf")
    if pdf and st.session_state.get("pdf_name") != pdf.name:
        with st.spinner("Indexing PDF..."):
            chunks = chunk_pages(load_pdf(pdf))
            st.session_state.store = VectorStore(chunks)
            st.session_state.pdf_name = pdf.name
            st.session_state.messages = []
        st.success(f"Indexed {len(chunks)} chunks")

for m in st.session_state.get("messages", []):
    st.chat_message(m["role"]).write(m["content"])

if q := st.chat_input("Ask something about your PDF"):
    if "store" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        st.chat_message("user").write(q)
        reply, hits = answer(st.session_state.store, q, st.session_state.messages)
        st.chat_message("assistant").write(reply)
        with st.expander("Sources"):
            for h in hits:
                st.caption(f"Page {h['page']}")
                st.write(h["text"])
        st.session_state.messages += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": reply},
        ]
