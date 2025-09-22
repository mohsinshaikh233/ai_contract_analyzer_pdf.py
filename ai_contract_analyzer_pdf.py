import pdfplumber
import docx
import re

def load_pdf(path):
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)

def load_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs if p.text])

def load_document(path):
    if path.endswith(".pdf"):
        return load_pdf(path)
    elif path.endswith(".docx"):
        return load_docx(path)
    else:
        raise ValueError("Unsupported file format")

def clean_text(text):
    t = text.replace("\r", "\n")
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

def chunk_text(text, size=300, overlap=50):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i:i+size])
        chunks.append(chunk)
        i += size - overlap
    return chunks

# embedding_store.py
# Install: pip install sentence-transformers faiss-cpu

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class EmbeddingStore:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def build_index(self, chunks):
        self.chunks = chunks
        embeddings = self.model.encode(chunks, convert_to_numpy=True)
        embeddings = np.array(embeddings).astype("float32")
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def query(self, question, top_k=3):
        q_emb = self.model.encode([question], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb, top_k)
        return [self.chunks[i] for i in I[0]]

# qa_model.py
# Install: pip install transformers torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class QAModel:
    def __init__(self, model_name="google/flan-t5-small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate(self, question, contexts):
        context_text = "\n".join(contexts)
        prompt = f"Context: {context_text}\n\nQuestion: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=200)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

# app.py
# Install: pip install streamlit

import streamlit as st
from processor import load_document, clean_text, chunk_text
from embedding_store import EmbeddingStore
from qa_model import QAModel
import os

st.title("AI Contract & Policy Analyzer (Free RAG Pipeline)")

uploaded = st.file_uploader("Upload PDF/DOCX", type=["pdf", "docx"])

if uploaded:
    path = os.path.join("uploads", uploaded.name)
    os.makedirs("uploads", exist_ok=True)
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())

    st.success(f"Uploaded {uploaded.name}")

    raw = load_document(path)
    cleaned = clean_text(raw)
    chunks = chunk_text(cleaned)

    store = EmbeddingStore()
    store.build_index(chunks)

    qa = QAModel()

    query = st.text_input("Ask a question about the document:")
    if query:
        results = store.query(query, top_k=3)
        st.subheader("Top retrieved passages:")
        for r in results:
            st.write(r)

        answer = qa.generate(query, results)
        st.subheader("Answer:")
        st.write(answer)
