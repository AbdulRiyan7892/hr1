import os
import streamlit as st

# ========================
# SET GROQ API KEY
# ========================
groq_key = st.secrets["GROQ_API_KEY"]


# ========================
# LangChain Imports
# ========================
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# ========================
# Load FAISS Vector DB
# ========================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "hr_db",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

# ========================
# LLM (Groq: Llama 3)
# ========================
llm = ChatGroq(
    groq_api_key=os.environ["GROQ_API_KEY"],
   
    model="llama-3.1-8b-instant",
    temperature=0.1,
    max_tokens=512
)

# ========================
# RAG Prompt
# ========================
template = """
You are an HR Assistant AI. Use the context to answer clearly.

Context:
{context}

Question:
{question}

Helpful Answer:
"""

prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

# ========================
# Build RAG Chain
# ========================
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)

# ========================
# Streamlit UI
# ========================
st.title("HR Assistant BOT")

query = st.text_input("Ask any HR question:")

if query:
    with st.spinner("Thinking..."):
        answer = rag_chain.invoke(query)

    st.write("### Answer:")
    st.write(answer.content)
