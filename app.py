import os
import streamlit as st
import pandas as pd

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA

# API token (from Hugging Face Secrets)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Load CSV
df = pd.read_csv("cleaned_courses.csv")

# Convert rows to text
texts = []
for _, row in df.iterrows():
    text = f"""
    Course Name: {row['name']}
    Field: {row['field']}
    Year: {row['year']}
    Description: {row['description']}
    """
    texts.append(text)

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector store
vectorstore = FAISS.from_texts(texts, embeddings)

# LLM
llm = HuggingFaceHub(
    repo_id="google/flan-t5-base",
    model_kwargs={"temperature": 0.3}
)

# RAG Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever()
)

# Streamlit UI
st.title("🎓 University Courses RAG Application")

query = st.text_input("Ask a question about courses:")

if query:
    response = qa.run(query)
    st.success(response)
