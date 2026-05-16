# 🎓 Project Saarthi

## AI Career & Learning Copilot

Project Saarthi is an AI-powered educational assistant built using Gemma, RAG (Retrieval-Augmented Generation), Gradio, and Vector Databases.

It helps students with:

* AI engineering roadmaps
* Placement preparation
* DSA learning
* Resume analysis
* Mock interviews
* Multilingual learning
* Personalized study assistance

The project combines:

* General AI knowledge
* Uploaded study materials
* Resume analysis workflows
* AI interview simulation

into one intelligent educational platform.

---

# 🚀 Features

## 💬 AI Mentor

Students can ask questions related to:

* DSA
* AI Engineering
* Placements
* Career guidance
* Interview preparation
* Technical concepts

The mentor:

* explains concepts clearly
* supports multilingual learning
* generates roadmaps
* provides practical guidance

---

## 📘 Hybrid RAG System

The system supports:

* uploaded PDFs
* custom study materials
* notes
* textbooks
* interview prep docs

The AI:

1. searches uploaded materials
2. checks relevance
3. uses study material if relevant
4. otherwise answers using Gemma’s general knowledge

This creates a Hybrid AI System.

---

## 📄 Resume Analyzer

Students can upload resumes.

The AI provides:

* strengths
* weaknesses
* ATS suggestions
* missing skills
* placement guidance
* project recommendations
* resume score

---

## 🎤 AI Mock Interview System

Supports:

* HR Interviews
* DSA Interviews
* AI/ML Interviews
* System Design Interviews

The AI:

* asks interview questions
* evaluates answers
* gives feedback
* asks follow-up questions

---

## 🌍 Multilingual Learning

Supports:

* English
* Hindi
* Telugu
* Tamil
* Urdu

Students can learn concepts in regional languages.

---

# 🧠 Core Concepts Used

## 1. Local LLM Inference

We used:

* Ollama
* Gemma 3

This allows:

* local AI execution
* offline AI usage
* privacy-focused workflows

---

## 2. RAG (Retrieval-Augmented Generation)

RAG allows AI to answer using uploaded documents.

### RAG Flow

```text
PDF
 ↓
Chunking
 ↓
Embeddings
 ↓
Vector Database
 ↓
Semantic Search
 ↓
Context to Gemma
 ↓
AI Response
```

---

## 3. Embeddings

Text is converted into numerical vectors using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This enables semantic similarity search.

---

## 4. Vector Database

We used:

```text
ChromaDB
```

to store embeddings.

This helps retrieve relevant study material.

---

## 5. Hybrid AI Architecture

The system intelligently decides:

```text
If relevant documents exist:
    use RAG
Else:
    use Gemma general knowledge
```

This prevents irrelevant retrieval issues.

---

# 🛠️ Tech Stack

| Technology             | Purpose                   |
| ---------------------- | ------------------------- |
| Python                 | Core programming language |
| Gradio                 | AI web interface          |
| Ollama                 | Local LLM execution       |
| Gemma 3                | Large Language Model      |
| LangChain              | RAG pipeline              |
| ChromaDB               | Vector database           |
| Sentence Transformers  | Embeddings                |
| PyPDF                  | PDF reading               |
| HuggingFace Embeddings | Embedding generation      |

---

# 📂 Project Structure

```text
ProjectSaarthi
│
├── app.py
│
├── knowledge
│   ├── rag.py
│   ├── sample.pdf
│   └── db
│
├── requirements.txt
│
└── README.md
```

---

# ⚙️ Installation & Setup

## 1. Clone Project

```bash
git clone <your-repo-url>
cd ProjectSaarthi
```

---

## 2. Install Python Libraries

```bash
pip install gradio
pip install ollama
pip install pypdf
pip install langchain==0.1.20
pip install langchain-community==0.0.38
pip install sentence-transformers
pip install chromadb
```



# 🤖 Ollama Setup

## Install Ollama

Download from:

```text
https://ollama.com
```

---

## Run Gemma

```bash
ollama run gemma3
```

This downloads and starts Gemma locally.

---

# 📘 Creating RAG Database

## Step 1

Add PDFs inside:

```text
knowledge/
```

Example:

* DSA notes
* AI roadmaps
* interview preparation docs
* textbooks

---

## Step 2

Run:

```bash
python rag.py
```

This:

* loads PDFs
* splits text
* creates embeddings
* stores vectors in ChromaDB

---

# ▶️ Running The Application

Run:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

---

# 🔄 Workflow Architecture

## Main AI Mentor Flow

```text
User Question
      ↓
Hybrid Retrieval System
      ↓
Relevant Docs?
   ↙        ↘
 YES         NO
 ↓            ↓
Use RAG    Use Gemma
      ↓
Generate Response
      ↓
Return to User
```

---

# 📄 Resume Analyzer Flow

```text
Upload Resume PDF
       ↓
Extract Text
       ↓
Send to Gemma
       ↓
AI Analysis
       ↓
Feedback + Suggestions
```

---

# 🎤 Mock Interview Flow

```text
Select Interview Type
       ↓
AI Generates Question
       ↓
Student Answers
       ↓
AI Evaluates Response
       ↓
Feedback + Next Question
```

---

# 🌟 Why Project Saarthi?

Many students struggle with:

* lack of mentorship
* expensive coaching
* language barriers
* placement confusion
* resume preparation
* interview preparation

Project Saarthi aims to provide:

```text
Personalized AI mentorship for every student.
```

---

# 🎯 Key Highlights

✅ Local AI using Gemma

✅ Hybrid RAG Architecture

✅ Resume Analysis

✅ AI Mock Interviews

✅ Multilingual Learning

✅ Personalized Roadmaps

✅ Vector Database Integration

✅ Educational AI Platform

---

# 🚀 Future Improvements

Planned future features:

* Voice AI
* AI Quiz Generator
* Adaptive Learning
* Web Search Integration
* Progress Dashboard
* Coding Interview Simulation
* Personalized Memory System
* Mobile App

---

# 📸 Demo Features

The demo showcases:

* AI mentorship
* multilingual explanations
* roadmap generation
* resume analysis
* mock interviews
* RAG-based learning

---


# 🙌 Acknowledgements

Special thanks to:

* Google Gemma
* Ollama
* Gradio
* LangChain
* ChromaDB
* HuggingFace

for enabling open AI development.
