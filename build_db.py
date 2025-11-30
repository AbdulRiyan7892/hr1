import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ======================
# Load a single PDF
# ======================
pdf_path = "hr_policy.pdf"   # <--- Make sure this file exists in the same folder

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"\n❌ File not found: {pdf_path}\nPlace hr_policy.pdf next to build_db.py")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

# ======================
# Split PDF into chunks
# ======================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=80
)

docs = text_splitter.split_documents(documents)

# ======================
# Embeddings Model
# ======================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ======================
# Create FAISS Vector DB
# ======================
db = FAISS.from_documents(docs, embeddings)

db.save_local("hr_db")

print("\n✅ Vector Database created successfully from hr_policy.pdf → saved in hr_db/")
