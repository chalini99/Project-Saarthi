import gradio as gr
import google.generativeai as genai
import os
import json
import io
from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
# ============================================
# LOAD VECTOR DATABASE
# ============================================

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="knowledge/db",
    embedding_function=embedding
)

genai_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "models/gemini-2.5-flash")
# ============================================
# SYSTEM PROMPT
# ============================================

SYSTEM_PROMPT = """
You are Project Saarthi,
an AI Career & Learning Copilot.

You help students with:
- AI engineering roadmap
- placements
- DSA
- interview preparation
- resume guidance
- career planning
- technical concepts

You can explain concepts in:
- English
- Hindi
- Telugu
- Tamil
- Urdu

IMPORTANT RULES:
- Explain concepts clearly and simply
- Be student-friendly
- Use step-by-step explanations
- Keep answers practical
- Support multilingual learning

If user asks for roadmap:
Generate:
- weekly plan
- daily goals
- resources
- projects
- interview preparation strategy

If study material context is provided:
- use it intelligently
- do NOT blindly depend on it
- combine with your own knowledge
"""

# ============================================
# MEMORY SYSTEM
# ============================================

MEMORY_FILE = "memory.json"

def load_memory():

    if not os.path.exists(MEMORY_FILE):

        with open(MEMORY_FILE, "w") as f:
            json.dump({}, f)

    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(memory):

    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=4)

def update_memory(user_message):

    memory = load_memory()

    msg = user_message.lower()

    # ====================================
    # WEAK TOPICS
    # ====================================

    weak_topics = []

    topics = [
        "dsa",
        "recursion",
        "dynamic programming",
        "graphs",
        "system design",
        "dbms",
        "os",
        "oops",
        "ai",
        "ml"
    ]

    for topic in topics:

        if (
            f"weak in {topic}" in msg
            or f"struggle with {topic}" in msg
        ):

            weak_topics.append(topic)

    if weak_topics:

        memory["weak_topics"] = weak_topics

    # ====================================
    # TARGET ROLE
    # ====================================

    roles = [
        "ai engineer",
        "software engineer",
        "data scientist",
        "ml engineer"
    ]

    for role in roles:

        if role in msg:
            memory["target_role"] = role

    # ====================================
    # LANGUAGE PREFERENCE
    # ====================================

    languages = [
        "english",
        "hindi",
        "telugu",
        "tamil",
        "urdu"
    ]

    for lang in languages:

        if f"in {lang}" in msg:
            memory["preferred_language"] = lang

    save_memory(memory)

def memory_context():

    memory = load_memory()

    if not memory:
        return "No memory available."

    return json.dumps(memory, indent=2)




# ============================================
# AI CHAT FUNCTION
# ============================================

def chat_with_ai(message, history):
    update_memory(message)

    memory_data = memory_context()
    # ============================================
    # RAG RETRIEVAL
    # ============================================

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.get_relevant_documents(message)

    rag_context = ""

    for doc in docs:
        rag_context += doc.page_content + "\n\n"

    results = vectorstore.similarity_search_with_score(
        message,
        k=3
    )

    relevant_chunks = []

    for doc, score in results:

        if score < 0.7:
            relevant_chunks.append(doc.page_content)

    use_rag = len(relevant_chunks) > 0

    context = "\n\n".join(relevant_chunks)

    if use_rag:

        final_prompt = f"""
        Use the following study material context if relevant.

        STUDY MATERIAL:
        {context}

        USER QUESTION:
        {message}

        Explain clearly for a student.
        """

        source_label = "📘 Using uploaded study materials"

    else:

        final_prompt = f"""
        
        STUDENT MEMORY:
        {memory_data}
        STUDY MATERIAL CONTEXT:
        {rag_context}
        USER QUESTION:
        {message}

        Answer using your own knowledge.
        """

        source_label = "🧠 Using Gemma general knowledge"

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    for human, assistant in history:

        messages.append({
            "role": "user",
            "content": human
        })

        messages.append({
            "role": "assistant",
            "content": assistant
        })

    messages.append({
        "role": "user",
        "content": final_prompt
    })

    response = genai_client.models.generate_content(
        model=MODEL_NAME,
        contents=final_prompt
    )

    answer = response.text
    final_answer = f"""
{source_label}

---

{answer}
"""

    return final_answer

# ============================================
# RESUME ANALYZER
# ============================================

def analyze_resume(pdf_file):

    text = ""
    file_path = None
    file_bytes = None

    if isinstance(pdf_file, dict):
        file_path = pdf_file.get("name") or pdf_file.get("tmp_path")
        data = pdf_file.get("data")
        if isinstance(data, (bytes, bytearray)):
            file_bytes = data
    elif hasattr(pdf_file, "read"):
        file_bytes = pdf_file.read()
    elif isinstance(pdf_file, str):
        file_path = pdf_file

    if file_path and not file_path.lower().endswith(".pdf"):
        return "❌ Please upload a valid PDF file."

    try:
        if file_bytes is not None:
            reader = PdfReader(io.BytesIO(file_bytes))
        elif file_path is not None:
            reader = PdfReader(file_path)
        else:
            return "❌ No resume file was uploaded."
    except Exception as e:
        return f"❌ Failed to read PDF file: {e}"

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    if not text:
        return "❌ Could not extract text from this PDF. Please upload a valid resume file."

    prompt = f"""
    Analyze this resume carefully.

    Give:
    - strengths
    - weaknesses
    - missing skills
    - ATS improvement tips
    - placement suggestions
    - project recommendations
    - resume score out of 10

    Resume:
    {text}
    """

    response = genai_client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text

# ============================================
# MOCK INTERVIEW
# ============================================


# ============================================
# MOCK INTERVIEW
# ============================================

def mock_interview(role, message, history):

    system_prompt = f"""
    You are a professional interviewer.

    Conduct a mock interview for:
    {role}

    Rules:
    - Ask one question at a time
    - Evaluate student's answer
    - Give improvement feedback
    - Ask next question
    - Be realistic but encouraging
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    for human, assistant in history:

        messages.append({
            "role": "user",
            "content": human
        })

        messages.append({
            "role": "assistant",
            "content": assistant
        })

    messages.append({
        "role": "user",
        "content": message
    })

    response = ollama.chat(
        model="gemma3",
        messages=messages
    )

    return response["message"]["content"]
# ============================================
# USER PDF RAG UPLOAD
# ============================================

def upload_study_material(pdf_files):

    global vectorstore

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    all_docs = []

    for pdf in pdf_files:

        loader = PyPDFLoader(pdf.name)

        documents = loader.load()

        docs = text_splitter.split_documents(documents)

        all_docs.extend(docs)

    # ADD TO VECTOR DATABASE
    vectorstore.add_documents(all_docs)

    return f"""
    ✅ Successfully uploaded and processed
    {len(pdf_files)} study material files.

    Saarthi can now answer questions
    using these documents.
    """

# ============================================
# CUSTOM CSS
# ============================================

custom_css = """

/* MAIN BACKGROUND */

body, .gradio-container {
    background: linear-gradient(
        135deg,
        #0f172a,
        #111827,
        #1e293b
    ) !important;

    color: white !important;
}

/* MAIN CONTAINER */

.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
    padding: 20px !important;
    font-family: 'Segoe UI', sans-serif !important;
}

/* REMOVE FOOTER */

footer {
    display: none !important;
}

/* HEADINGS */

h1 {
    text-align: center !important;
    font-size: 52px !important;
    font-weight: 800 !important;
    color: white !important;
}

h2 {
    text-align: center !important;
    color: #cbd5e1 !important;
}

h3, h4 {
    color: white !important;
}

/* NORMAL TEXT */

p, li, label, span {
    color: #e2e8f0 !important;
}

/* FEATURE CARDS */

.gr-column {
    background: rgba(255,255,255,0.05) !important;

    border: 1px solid rgba(255,255,255,0.08) !important;

    border-radius: 20px !important;

    padding: 20px !important;

    backdrop-filter: blur(12px);

    box-shadow: 0 8px 32px rgba(0,0,0,0.3);

    margin-bottom: 15px !important;
}

/* CHAT WINDOW */

.message-wrap,
.bubble-wrap,
.chatbot {
    border-radius: 18px !important;
}

/* TEXTBOX */

textarea {
    background: rgba(255,255,255,0.06) !important;

    color: white !important;

    border-radius: 14px !important;

    border: 1px solid rgba(255,255,255,0.1) !important;
}

/* INPUTS */

input {
    color: white !important;
}

/* BUTTONS */

button {
    border-radius: 14px !important;

    border: none !important;

    background: linear-gradient(
        90deg,
        #7c3aed,
        #2563eb
    ) !important;

    color: white !important;

    font-weight: 600 !important;

    transition: 0.3s ease !important;
}

button:hover {
    transform: scale(1.03);

    box-shadow: 0 0 20px rgba(124,58,237,0.5);
}

/* TABS */

.tab-nav {
    background: rgba(255,255,255,0.04) !important;

    border-radius: 16px !important;

    padding: 8px !important;
}

.tabitem {
    background: rgba(255,255,255,0.03) !important;

    border-radius: 20px !important;

    padding: 20px !important;
}

/* RADIO */

.gr-radio {
    background: rgba(255,255,255,0.04) !important;

    padding: 15px !important;

    border-radius: 16px !important;
}

/* FILE UPLOAD */

.file-wrap {
    background: rgba(255,255,255,0.03) !important;

    border-radius: 16px !important;
}

/* SCROLLBAR */

::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-thumb {
    background: #7c3aed;
    border-radius: 10px;
}

.gr-box,
.gr-panel,
.gr-form,
.gr-group,
.gr-block,
.gr-chatbot,
.gradio-chatbot,
.gr-chatbot-container,
.gr-textbox,
.gr-input,
.gr-file,
.gr-file-upload,
.gr-dataframe,
.gradio-container .panel {
    background: rgba(15, 23, 42, 0.85) !important;

    color: white !important;

    border: 1px solid rgba(255,255,255,0.08) !important;

    border-radius: 18px !important;
}

/* CHAT AREA */

.message,
.message-row,
.bot,
.user {
    background: rgba(255,255,255,0.06) !important;

    color: white !important;

    border-radius: 14px !important;
}

/* CHAT INPUT */

textarea,
input {
    background: rgba(255,255,255,0.05) !important;

    color: white !important;
}

/* FILE AREA */

.upload-container {
    background: rgba(255,255,255,0.04) !important;
}

/* LABELS */

label {
    color: #e2e8f0 !important;
}

/* REMOVE RANDOM WHITE */

.dark {
    background: transparent !important;
}

:root {
    --block-background-fill: rgba(15,23,42,0.85) !important;
    --block-border-width: 0px !important;

    --body-background-fill: #0f172a !important;

    --input-background-fill: rgba(255,255,255,0.05) !important;

    --background-fill-primary: #0f172a !important;
    --background-fill-secondary: #111827 !important;

    --color-accent: #7c3aed !important;
    --color-accent-soft: #2563eb !important;

    --border-color-primary: rgba(255,255,255,0.08) !important;

    --body-text-color: white !important;

    --block-title-text-color: white !important;
}

/* FORCE ALL BLOCKS DARK */

.gradio-container * {
    color: white !important;
}

/* CHATBOT */

.message-wrap,
.message,
.bot,
.user,
.chatbot,
.gr-chatbot {
    background: rgba(255,255,255,0.04) !important;
    color: white !important;
}

/* TEXTBOX */

textarea,
input {
    background: rgba(255,255,255,0.05) !important;
    color: white !important;
}

/* FILE UPLOAD */

.upload-container,
.gr-file {
    background: rgba(255,255,255,0.04) !important;
}

/* REMOVE WHITE BOXES */

.gr-box,
.gr-panel,
.gr-form,
.gr-group,
.gr-block {
    background: rgba(15,23,42,0.85) !important;
}

"""


# ============================================
# UI
# ============================================

with gr.Blocks() as demo:
    # HERO SECTION

    gr.Markdown(
        """
        # 🎓 Project Saarthi
        
        ## AI Career & Learning Copilot
        
        Multilingual AI mentorship powered by Gemma + Hybrid RAG
        
        🚀 Roadmaps • 📄 Resume AI • 🎤 Mock Interviews • 🌍 Multilingual Learning
        """
    )

    # FEATURE CARDS

    with gr.Row():

        with gr.Column():
            gr.Markdown(
                """
                ### 📘 AI Mentor
                
                Personalized learning guidance for students.
                """
            )

        with gr.Column():
            gr.Markdown(
                """
                ### 📄 Resume Analyzer
                
                AI-powered resume feedback and ATS suggestions.
                """
            )

        with gr.Column():
            gr.Markdown(
                """
                ### 🎤 Mock Interviews
                
                Practice HR, DSA, AI/ML, and System Design interviews.
                """
            )

    # ====================================
    # TABS
    # ====================================

    with gr.Tabs():

        # ====================================
        # AI MENTOR TAB
        # ====================================

        with gr.Tab("💬 AI Mentor"):

            gr.Markdown(
                """
                Ask about:
                - AI Engineering
                - DSA
                - Placements
                - Interview Prep
                - Career Roadmaps
                gr.Markdown(
    
               📘 RAG Enabled

                Saarthi can answer using:
                - uploaded study materials
                - notes
                - resumes
                - PDFs

                Upload documents in:
                📘 Study Material RAG
            """

            )

            gr.ChatInterface(
                fn=chat_with_ai,
                chatbot=gr.Chatbot(height=500),
                textbox=gr.Textbox(
                    placeholder="Ask about placements, DSA, AI engineering...",
                    container=False
                )
            )

        # ====================================
        # RESUME ANALYZER TAB
        # ====================================

        with gr.Tab("📄 Resume Analyzer"):

            gr.Markdown(
                """
                Upload your resume and get:
                - ATS feedback
                - improvement suggestions
                - skill recommendations
                - placement guidance
                """
            )

            pdf_input = gr.File(
                label="Upload Resume PDF"
            )

            analyze_btn = gr.Button("Analyze Resume")

            resume_output = gr.Textbox(
                lines=20,
                label="AI Resume Feedback"
            )

            analyze_btn.click(
                fn=analyze_resume,
                inputs=pdf_input,
                outputs=resume_output
            )
                # ====================================
        # STUDY MATERIAL UPLOAD TAB
        # ====================================

        with gr.Tab("📘 Study Material RAG"):

            gr.Markdown(
                """
                Upload your own study materials.

                Saarthi will learn from:
                - PDFs
                - Notes
                - Interview Prep Docs
                - Textbooks
                """
            )

            study_files = gr.File(
                file_count="multiple",
                label="Upload Study Material PDFs"
            )

            upload_btn = gr.Button(
                "Process Study Materials"
            )

            upload_output = gr.Textbox(
                label="Upload Status"
            )

            upload_btn.click(
                fn=upload_study_material,
                inputs=study_files,
                outputs=upload_output
            )

        # ====================================
        # MOCK INTERVIEW TAB
        # ====================================

        with gr.Tab("🎤 Mock Interview"):

            gr.Markdown(
                """
                Practice interviews with AI.
                """
            )

            role_dropdown = gr.Radio(
                choices=[
                    "HR Interview",
                    "DSA Interview",
                    "AI/ML Interview",
                    "System Design Interview"
                ],
                value="HR Interview",
                label="Select Interview Type"
            )

            gr.ChatInterface(
                fn=lambda message, history, role: mock_interview(
                    role,
                    message,
                    history
                ),
                additional_inputs=[role_dropdown],
                chatbot=gr.Chatbot(height=400),
                textbox=gr.Textbox(
                    placeholder="Answer the interview question...",
                    container=False
                )
            )

# ============================================
# LAUNCH
# ============================================

demo.launch(css=custom_css)