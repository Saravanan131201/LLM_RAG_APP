# 📄 PDF Question Answering System using RAG

## 🚀 Overview

PDF Question Answering System is an AI-powered application built using Retrieval-Augmented Generation (RAG) that allows users to upload PDF documents and ask natural language questions. The system retrieves the most relevant information from the uploaded document and generates context-aware answers using a Large Language Model (LLM).

---

## ✨ Features

* 📂 Upload PDF documents
* 🔍 Automatic PDF indexing and vectorization
* ✂️ Intelligent text chunking
* 🧠 Semantic search using HuggingFace Embeddings
* 🗄️ Pinecone Vector Database integration
* 🤖 Answer generation using Llama 3.3 70B via Groq
* 💬 Interactive chat-based interface using Streamlit
* 🔒 Duplicate PDF detection using SHA-256 hashing
* ⚡ Real-time retrieval and response generation
* 🗑️ Clear chat functionality

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### AI / LLM

* Groq (Llama 3.3 70B Versatile)
* LangChain

### Embeddings

* BAAI/bge-base-en-v1.5

### Vector Database

* Pinecone

### Document Processing

* PyPDFLoader
* RecursiveCharacterTextSplitter

---

## 🏗️ Architecture

PDF Upload
↓
PDF Parsing (PyPDFLoader)
↓
Text Chunking
↓
Embeddings Generation
↓
Pinecone Vector Database
↓
Semantic Retrieval
↓
Llama 3.3 70B (Groq)
↓
Answer Generation

---

## 📂 Project Structure

LLM_RAG_APP/

├── app.py

├── requirements.txt

├── .env

├── indexed_files.json

├── uploads/

└── README.md

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/Saravanan131201/LLM_RAG_APP.git

cd LLM_RAG_APP
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux / Mac:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root and add:

```env
GROQ_API_KEY=your_groq_api_key

PINECONE_API_KEY=your_pinecone_api_key

PINECONE_INDEX=your_pinecone_index_name
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

The application will open in your browser automatically.

---

## 📋 How It Works

1. Upload a PDF document.
2. The document is parsed and split into chunks.
3. Embeddings are generated using BAAI/bge-base-en-v1.5.
4. Embeddings are stored in Pinecone.
5. User asks a question.
6. Relevant chunks are retrieved using semantic search.
7. Retrieved context is passed to Llama 3.3 70B.
8. AI generates a context-aware answer.

---

## 🎯 Skills Demonstrated

* Retrieval-Augmented Generation (RAG)
* Large Language Models (LLMs)
* Vector Databases
* Semantic Search
* Prompt Engineering
* LangChain
* Pinecone
* Streamlit Application Development
* End-to-End AI System Design

---

## 🔮 Future Enhancements

* Support for multiple PDFs simultaneously
* Citation-based answers
* Conversational memory
* Hybrid Search (Dense + Sparse Retrieval)
* Source highlighting
* Multi-document querying
* Docker deployment

---

## 👨‍💻 Author

Saravanan S

GitHub: https://github.com/Saravanan131201

LinkedIn: www.linkedin.com/in/saravanan-s1312
---

⭐ If you found this project useful, consider giving it a star!
