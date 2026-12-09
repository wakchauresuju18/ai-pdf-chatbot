# AI PDF Chatbot (RAG)

Chat with any PDF. Pipeline: PDF → chunks → sentence-transformer embeddings → FAISS search → Claude answers with page citations.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY
streamlit run app.py
```

## Files
- `rag.py` – loading, chunking, vector store, answer generation
- `app.py` – Streamlit chat UI
