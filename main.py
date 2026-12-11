
import os
import json
import ast
import operator
from datetime import datetime

import streamlit as st
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
MEMORY_FILE = "memory.json"

API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="Smart AI Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Smart AI Agent with Memory")
st.caption(
    "An AI assistant with conversation memory, PDF question answering, "
    "and built-in tools."
)

if not API_KEY:
    st.error(
        "Gemini API key not found. Please configure GEMINI_API_KEY "
        "in your .env file."
    )
    st.stop()

client = genai.Client(api_key=API_KEY)


# ==========================================
# 2. PERSISTENT CONVERSATION MEMORY
# ==========================================

def load_memory():
    """Load saved conversation history from memory.json."""

    try:
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

                if isinstance(data, list):
                    return data

    except (json.JSONDecodeError, OSError):
        st.warning("Could not read saved memory. Starting a new conversation.")

    return []


def save_memory(messages):
    """Save conversation history to memory.json."""

    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as file:
            json.dump(
                messages,
                file,
                indent=4,
                ensure_ascii=False
            )

    except OSError as error:
        st.error(f"Could not save conversation memory: {error}")


if "messages" not in st.session_state:
    st.session_state.messages = load_memory()

if "documents" not in st.session_state:
    st.session_state.documents = []

if "embeddings" not in st.session_state:
    st.session_state.embeddings = []


# ==========================================
# 3. CALCULATOR TOOL
# ==========================================

def calculator(expression: str) -> str:
    """Safely calculate basic mathematical expressions."""

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv
    }

    def evaluate(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numbers are allowed.")

        if isinstance(node, ast.BinOp):
            operation = allowed_operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported mathematical operation.")

            return operation(
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp):
            operation = allowed_operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported mathematical operation.")

            return operation(evaluate(node.operand))

        raise ValueError("Invalid mathematical expression.")

    try:
        parsed_expression = ast.parse(expression, mode="eval")
        result = evaluate(parsed_expression.body)
        return str(result)

    except Exception as error:
        return f"Calculation error: {error}"


# ==========================================
# 4. DATE AND TIME TOOL
# ==========================================

def get_current_datetime() -> str:
    """Return the current system date and time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================
# 5. PDF TEXT PROCESSING
# ==========================================

def split_text(text, chunk_size=1000, overlap=200):
    """Split document text into overlapping chunks."""

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 6. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

def create_embeddings(chunks):
    """Generate embeddings for document chunks."""

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=chunks
    )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


# ==========================================
# 7. RETRIEVE RELEVANT DOCUMENT CONTENT
# ==========================================

def retrieve_relevant_chunks(question, top_k=3):
    """Find the most relevant PDF chunks using cosine similarity."""

    documents = st.session_state.documents
    embeddings = st.session_state.embeddings

    if not documents or not embeddings:
        return []

    try:
        query_response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question
        )

        query_embedding = np.array(
            query_response.embeddings[0].values
        )

        document_embeddings = np.array(embeddings)

        query_norm = np.linalg.norm(query_embedding)
        document_norms = np.linalg.norm(
            document_embeddings,
            axis=1
        )

        similarities = np.dot(
            document_embeddings,
            query_embedding
        ) / (document_norms * query_norm + 1e-10)

        best_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            documents[index]
            for index in best_indices
        ]

    except Exception as error:
        st.error(f"Document retrieval error: {error}")
        return []


# ==========================================
# 8. AI AGENT RESPONSE GENERATION
# ==========================================

def generate_answer(question):
    """Generate an answer using Gemini, memory, PDF context, and tools."""

    # Retrieve relevant PDF information
    relevant_chunks = retrieve_relevant_chunks(question)

    document_context = "\n\n".join(relevant_chunks)

    if not document_context:
        document_context = "No PDF document context is available."

    # Retrieve recent conversation history
    history = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in st.session_state.messages[-11:-1]
    )

    if not history:
        history = "No previous conversation."

    # Build the agent prompt
    prompt = f"""
You are a helpful and intelligent AI assistant.

Your responsibilities:
1. Answer questions clearly and accurately.
2. Use the conversation history to remember previous discussions.
3. Use the provided document context when answering questions about uploaded PDFs.
4. Use the calculator tool for mathematical calculations.
5. Use the date and time tool when the user asks about the current date or time.
6. If the document does not contain the requested information, say so.
7. Do not invent information.

CONVERSATION HISTORY:
{history}

RELEVANT PDF DOCUMENT CONTEXT:
{document_context}

CURRENT USER QUESTION:
{question}

Provide a useful and direct answer.
"""

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    calculator,
                    get_current_datetime
                ],
                temperature=0.4
            )
        )

        if response.text:
            return response.text

        return "I could not generate a response. Please try again."

    except Exception as error:
        return f"An error occurred while generating the answer: {error}"


# ==========================================
# 9. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:
    st.header("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if st.button("Process PDF", use_container_width=True):

        if uploaded_file is not None:

            try:
                with st.spinner("Processing PDF document..."):

                    pdf_reader = PdfReader(uploaded_file)

                    extracted_text = ""

                    for page in pdf_reader.pages:
                        page_text = page.extract_text()

                        if page_text:
                            extracted_text += page_text + "\n"

                    if not extracted_text.strip():
                        st.error(
                            "No readable text was found in this PDF."
                        )

                    else:
                        chunks = split_text(extracted_text)

                        embeddings = create_embeddings(chunks)

                        st.session_state.documents = chunks
                        st.session_state.embeddings = embeddings

                        st.success("Document ready for questions.")

            except Exception as error:
                st.error(f"PDF processing failed: {error}")

        else:
            st.warning("Please upload a PDF first.")

    st.divider()

    st.header("🧠 Conversation Memory")

    st.write(
        f"Saved messages: {len(st.session_state.messages)}"
    )

    if st.button("Clear Conversation", use_container_width=True):

        st.session_state.messages = []

        save_memory([])

        st.rerun()

    st.caption(
        "Conversation history is saved locally in memory.json."
    )


# ==========================================
# 10. DISPLAY CONVERSATION HISTORY
# ==========================================

for message in st.session_state.messages:

    role = message.get("role", "assistant")
    content = message.get("content", "")

    if role not in ["user", "assistant"]:
        continue

    with st.chat_message(role):
        st.markdown(content)


# ==========================================
# 11. CHAT INPUT AND RESPONSE
# ==========================================

user_question = st.chat_input(
    "Ask me anything..."
)

if user_question:

    # Save and display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    save_memory(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            answer = generate_answer(user_question)

        st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    save_memory(st.session_state.messages)
