import os
import json
import hashlib
import uuid

import streamlit as st

from dotenv import load_dotenv

from pinecone import Pinecone

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.question_answering import load_qa_chain

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from langchain_pinecone import PineconeVectorStore




# ====================================
# ENVIRONMENT
# ====================================

load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = os.getenv("PINECONE_INDEX")

UPLOAD_FOLDER = "uploads"

TRACK_FILE = "indexed_files.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ====================================
# TRACK INDEXED FILES
# ====================================

if not os.path.exists(TRACK_FILE):
    with open(TRACK_FILE, "w") as f:
        json.dump({}, f)


def load_indexed_files():

    with open(TRACK_FILE, "r") as f:

        return json.load(f)


def save_indexed_files(data):

    with open(TRACK_FILE, "w") as f:

        json.dump(data, f, indent=4)


# ====================================
# FILE HASH
# ====================================

def calculate_file_hash(file_bytes):

    return hashlib.sha256(file_bytes).hexdigest()


# ====================================
# EMBEDDINGS
# ====================================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)


# ====================================
# PINECONE
# ====================================

pc = Pinecone(api_key=PINECONE_API_KEY)

vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)


# ====================================
# CHUNKING
# ====================================

def chunk_document(file_path):

    loader = PyPDFLoader(file_path)

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=50
    )

    documents = splitter.split_documents(docs)

    return documents


# ====================================
# INDEX PDF
# ====================================

def index_pdf(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    file_hash = calculate_file_hash(file_bytes)

    indexed_files = load_indexed_files()

    if file_hash in indexed_files:

        return False, "PDF already indexed, You can ask your questions now !!!"

    save_path = os.path.join(
        UPLOAD_FOLDER,
        uploaded_file.name
    )

    with open(save_path, "wb") as f:

        f.write(file_bytes)

    documents = chunk_document(save_path)

    ids = [
        str(uuid.uuid4())
        for _ in range(len(documents))
    ]

    for doc in documents:

        doc.metadata["file_hash"] = file_hash

        doc.metadata["filename"] = uploaded_file.name

    vectorstore.add_documents(
        documents=documents,
        ids=ids
    )

    indexed_files[file_hash] = uploaded_file.name

    save_indexed_files(indexed_files)

    return True, "PDF indexed successfully, You can ask your questions now !!!"


# ====================================
# RETRIEVAL
# ====================================

def retrieve_query(query, k=3):

    docs = vectorstore.similarity_search(
        query,
        k=k
    )

    return docs


# ====================================
# LLM
# ====================================

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.5,
    max_tokens=512
)

chain = load_qa_chain(
    llm=llm,
    chain_type="stuff"
)


# ====================================
# ANSWER
# ====================================

def get_answer(query):

    docs = retrieve_query(query)

    answer = chain.run(
        input_documents=docs,
        question=query
    )

    return answer


# ====================================
# CHAT HISTORY
# ====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_file_hash" not in st.session_state:
    st.session_state.indexed_file_hash = None


# ====================================
# STREAMLIT UI
# ====================================

st.set_page_config(
    page_title="PDF RAG Chatbot",
    layout="wide"
)

st.title("📄 PDF Question Answering System")

st.subheader("Upload PDF")

uploaded_file = st.file_uploader(
    "Choose PDF",
    type=["pdf"]
)

if uploaded_file:

    current_hash = calculate_file_hash(
        uploaded_file.getvalue()
    )

    if st.session_state.indexed_file_hash != current_hash:

        with st.spinner("Checking and indexing PDF..."):

            status, message = index_pdf(
                uploaded_file
            )

        st.session_state.indexed_file_hash = current_hash

        if status:

            st.success(message)

        else:

            st.info(message)

st.divider()


# ====================================
# CLEAR CHAT
# ====================================

col1, col2 = st.columns([10, 1])

with col2:
    if st.session_state.messages:

        if st.button("🗑 Clear Chat"):

            st.session_state.messages = []

            st.rerun()

# ====================================
# DISPLAY CHAT HISTORY
# ====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


query = st.chat_input(
    "Ask Questions about your PDF..."
)


if query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Generating Answer..."):
            answer = get_answer(query)

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
