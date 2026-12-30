import gradio as gr
import speech_recognition as sr
from pydub import AudioSegment
from gradio import ChatMessage

import tempfile
import os
import re
import requests
import numpy as np

from pypdf import PdfReader

from llm_model import generate_text
from image_model import generate_image
from auth import signup, login


# ==========================================
# CONFIGURATION
# ==========================================

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

# PDF data is kept in memory for each Gradio browser session.
# It is cleared when the Python server restarts.
PDF_SESSIONS = {}


# ==========================================
# AUDIO PROCESSING
# ==========================================

def process_audio(audio_path):
    wav_path = None

    try:
        sound = AudioSegment.from_file(audio_path)

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp:
            wav_path = temp.name

        sound.export(wav_path, format="wav")

        recognizer = sr.Recognizer()

        with sr.AudioFile(wav_path) as source:
            audio = recognizer.record(source)

        return recognizer.recognize_google(audio)

    except sr.UnknownValueError:
        raise gr.Error("Speech not understood. Please speak clearly.")

    except sr.RequestError as e:
        raise gr.Error(f"Speech recognition error: {e}")

    finally:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


# ==========================================
# FILE HELPERS
# ==========================================

def get_file_path(file_data):
    if isinstance(file_data, dict):
        return file_data.get("path") or file_data.get("name")

    if isinstance(file_data, str):
        return file_data

    return (
        getattr(file_data, "path", None)
        or getattr(file_data, "name", None)
    )


def get_file_extension(file_data, file_path):
    original_name = ""

    if isinstance(file_data, dict):
        original_name = (
            file_data.get("orig_name")
            or file_data.get("name")
            or file_data.get("path")
            or ""
        )
    elif isinstance(file_data, str):
        original_name = file_data
    else:
        original_name = getattr(file_data, "orig_name", "") or file_path

    return os.path.splitext(original_name)[1].lower()


# ==========================================
# OLLAMA HELPERS
# ==========================================

def ollama_post(endpoint, payload, timeout=180):
    response = requests.post(
        f"{OLLAMA_URL}{endpoint}",
        json=payload,
        timeout=timeout
    )
    response.raise_for_status()
    return response.json()


def get_embeddings(texts):
    """Create embeddings in batches to avoid oversized requests."""
    if not texts:
        return []

    all_embeddings = []
    batch_size = 32

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        result = ollama_post(
            "/api/embed",
            {
                "model": EMBED_MODEL,
                "input": batch
            },
            timeout=300
        )

        all_embeddings.extend(result["embeddings"])

    return all_embeddings


# ==========================================
# PDF EXTRACTION AND CHUNKING
# ==========================================

def create_pdf_chunks(pdf_path, words_per_chunk=180, overlap=30):
    """
    Extract PDF text page by page and create overlapping chunks.
    Page numbers are retained so answers can refer to their source.
    """
    reader = PdfReader(pdf_path)

    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        words = page_text.split()

        if not words:
            continue

        start = 0
        while start < len(words):
            end = start + words_per_chunk
            chunk_text = " ".join(words[start:end]).strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

            if end >= len(words):
                break

            start += words_per_chunk - overlap

    return reader, chunks


def process_pdf(pdf_path):
    if not pdf_path or not os.path.isfile(pdf_path):
        raise gr.Error("The uploaded PDF could not be found.")

    try:
        print("PDF PROCESSING STARTED:", pdf_path)

        reader, chunks = create_pdf_chunks(pdf_path)

        if not chunks:
            raise gr.Error(
                "No readable text was found in this PDF. "
                "If it is a scanned document, OCR is required."
            )

        texts = [chunk["text"] for chunk in chunks]
        embeddings = get_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise gr.Error("Could not create embeddings for every PDF section.")

        pdf_data = []

        for chunk, embedding in zip(chunks, embeddings):
            pdf_data.append({
                "text": chunk["text"],
                "page": chunk["page"],
                "embedding": embedding
            })

        print(
            f"PDF PROCESSING COMPLETED: "
            f"{len(reader.pages)} pages, {len(pdf_data)} chunks"
        )

        return pdf_data, len(reader.pages)

    except requests.exceptions.ConnectionError:
        raise gr.Error(
            "Cannot connect to Ollama. Start Ollama and check that "
            "the required models are installed."
        )

    except requests.exceptions.Timeout:
        raise gr.Error("Ollama timed out while processing the PDF.")

    except gr.Error:
        raise

    except Exception as e:
        print("PDF PROCESSING ERROR:", str(e))
        raise gr.Error(f"PDF processing failed: {e}")


# ==========================================
# PDF RETRIEVAL
# ==========================================

def retrieve_pdf_context(question, pdf_data, top_k=5):
    if not pdf_data:
        return ""

    question_embedding = np.array(
        get_embeddings([question])[0],
        dtype=np.float32
    )

    document_embeddings = np.array(
        [item["embedding"] for item in pdf_data],
        dtype=np.float32
    )

    question_norm = np.linalg.norm(question_embedding)
    document_norms = np.linalg.norm(document_embeddings, axis=1)

    denominators = document_norms * question_norm

    similarities = np.divide(
        document_embeddings @ question_embedding,
        denominators,
        out=np.zeros(len(pdf_data), dtype=np.float32),
        where=denominators != 0
    )

    best_indices = np.argsort(similarities)[::-1][:top_k]

    selected = []
    for index in best_indices:
        item = pdf_data[int(index)]
        selected.append(
            f"[Page {item['page']}]\n{item['text']}"
        )

    return "\n\n".join(selected)


def ask_ollama_about_pdf(question, pdf_data, history):
    context = retrieve_pdf_context(question, pdf_data)

    if not context.strip():
        return "I could not find relevant text in the uploaded PDF."

    previous_messages = []

    for item in (history or [])[-6:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role", "")
        content = item.get("content", "")

        if role in ("user", "assistant") and isinstance(content, str):
            if content.strip():
                previous_messages.append({
                    "role": role,
                    "content": content
                })

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful PDF question-answering assistant. "
                "Answer using the supplied PDF context. Do not invent facts. "
                "If the answer is not supported by the context, say that "
                "you could not find it in the uploaded PDF. Cite page numbers "
                "using the [Page N] labels when possible. Use prior messages "
                "to understand follow-up questions, but treat the PDF context "
                "as the source for document-specific facts."
            )
        }
    ]

    messages.extend(previous_messages)

    messages.append({
        "role": "user",
        "content": (
            f"Relevant PDF context:\n{context}\n\n"
            f"Question: {question}"
        )
    })

    result = ollama_post(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False
        },
        timeout=300
    )

    return result["message"]["content"]


# ==========================================
# CONTINUOUS MULTIMODAL CHATBOT
# ==========================================

def chatbot(message, history, username=None, request: gr.Request = None):
    try:
        if not username:
            return "Please login to use the AI assistant."

        # Use Gradio's session hash to keep each browser session's PDF separate.
        session_id = request.session_hash if request is not None else None

        if not session_id:
            return "Unable to identify this chat session. Please refresh the page."

        prompt = ""
        files = []

        # Gradio MultimodalTextbox supplies a dictionary with text and files.
        if isinstance(message, dict):
            prompt = (message.get("text") or "").strip()
            files = message.get("files") or []

        elif isinstance(message, str):
            prompt = message.strip()

        else:
            return "Please enter text or upload a supported file."

        # Process all uploaded files in this chat message.
        for file_data in files:
            file_path = get_file_path(file_data)

            if not file_path or not os.path.isfile(file_path):
                return "Unable to access one of the uploaded files."

            extension = get_file_extension(file_data, file_path)

            # PDF: extract text, create embeddings, and save to this session.
            if extension == ".pdf":
                pdf_data, page_count = process_pdf(file_path)

                PDF_SESSIONS[session_id] = {
                    "username": str(username),
                    "filename": os.path.basename(file_path),
                    "pages": page_count,
                    "chunks": pdf_data
                }

                print(
                    f"PDF READY for {username}: "
                    f"{page_count} pages"
                )

                if not prompt:
                    return (
                        f"PDF successfully processed: "
                        f"**{page_count} pages**. "
                        "You can now ask questions about this document "
                        "in this same chat."
                    )

            # Audio: transcribe and use the transcription as the prompt.
            elif extension in (
                ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"
            ):
                print("AUDIO PROCESSING STARTED")
                prompt = process_audio(file_path)
                print("TRANSCRIPTION:", prompt)

            else:
                return (
                    f"Unsupported file type: {extension or 'unknown'}. "
                    "Upload a PDF or supported audio file."
                )

        # Allow the user to clear the active PDF from this session.
        if prompt.lower() in (
            "forget pdf",
            "remove pdf",
            "clear pdf",
            "close pdf"
        ):
            PDF_SESSIONS.pop(session_id, None)
            return "The active PDF has been removed from this chat session."

        if not prompt:
            return "Please enter a message or upload a PDF/audio file."

        # IMAGE GENERATION
        image_match = re.match(
            r"^\s*IMAGE\b\s*:?\s*(.*)$",
            prompt,
            flags=re.IGNORECASE | re.DOTALL
        )

        if image_match:
            image_prompt = image_match.group(1).strip()

            if not image_prompt:
                return "Please provide an image description after IMAGE."

            print("IMAGE GENERATION STARTED:", image_prompt)
            image = generate_image(image_prompt)

            return ChatMessage(
                role="assistant",
                content=gr.Image(
                    value=image,
                    label="Generated Image"
                )
            )

        # If this session has an active PDF owned by this logged-in user,
        # answer document questions with Ollama RAG.
        pdf_session = PDF_SESSIONS.get(session_id)

        if pdf_session and pdf_session.get("username") == str(username):
            print("ANSWERING FROM PDF:", pdf_session["filename"])

            return ask_ollama_about_pdf(
                prompt,
                pdf_session["chunks"],
                history
            )

        # Otherwise use the existing text model with recent chat history.
        conversation = []

        for item in (history or [])[-8:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role", "")
            content = item.get("content", "")

            if role in ("user", "assistant") and isinstance(content, str):
                if content.strip():
                    conversation.append(f"{role.capitalize()}: {content}")

        full_prompt = (
            "You are a helpful AI assistant. Continue the conversation "
            "naturally and use the previous messages to understand "
            "follow-up questions.\n\n"
            "Previous conversation:\n"
            + "\n".join(conversation)
            + f"\n\nCurrent user message:\n{prompt}\n\nAssistant:"
        )

        print("TEXT GENERATION STARTED:", prompt)
        return generate_text(full_prompt)

    except gr.Error:
        raise

    except requests.exceptions.ConnectionError:
        return (
            "Cannot connect to Ollama. Make sure Ollama is running "
            "and the required models are installed."
        )

    except requests.exceptions.Timeout:
        return "The AI request timed out. Please try again."

    except Exception as e:
        print("CHATBOT ERROR:", repr(e))
        return f"Something went wrong: {e}"


# ==========================================
# AUTHENTICATION CALLBACKS
# ==========================================

def create_account(username, password):
    success, message = signup(username, password)

    if success:
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            message
        )

    return (
        gr.update(visible=False),
        gr.update(visible=True),
        message
    )


def authenticate(username, password):
    success, result = login(username, password)

    if success:
        return (
            result,
            gr.update(visible=False),
            gr.update(visible=True),
            f"Welcome, {result}!"
        )

    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        result
    )


def logout():
    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        "You have successfully logged out."
    )


# ==========================================
# GRADIO APPLICATION
# ==========================================

with gr.Blocks(title="Multi Model AI Chatbot") as demo:

    user_session = gr.State(value=None)

    gr.Markdown("""
    # 🤖 Multi Model AI Chatbot

    ### Text | Audio | Image | PDF

    One AI interface for multiple AI models.
    """)

    # AUTHENTICATION
    with gr.Column(visible=True) as auth_section:

        with gr.Column(visible=True) as login_section:
            gr.Markdown("## 🔐 Login")

            login_username = gr.Textbox(
                label="Username",
                placeholder="Enter username"
            )

            login_password = gr.Textbox(
                label="Password",
                type="password"
            )

            login_button = gr.Button("Login", variant="primary")
            show_signup = gr.Button("Create New Account")

        with gr.Column(visible=False) as signup_section:
            gr.Markdown("## 📝 Create Account")

            signup_username = gr.Textbox(
                label="Username",
                placeholder="Choose a username"
            )

            signup_password = gr.Textbox(
                label="Password",
                type="password"
            )

            signup_button = gr.Button("Sign Up", variant="primary")
            show_login = gr.Button("Already have an account? Login")

        auth_status = gr.Markdown()

    # MAIN DASHBOARD
    with gr.Column(visible=False) as app_section:

        with gr.Row():
            welcome = gr.Markdown("## Welcome!")
            logout_button = gr.Button("Logout", variant="stop")

        gr.Markdown("""
        ### Your AI Assistant

        Chat normally, upload audio, generate images, or upload a PDF
        and ask questions about it in the same conversation.

        **PDF:** Upload a PDF using the chat attachment button, wait for
        the processing confirmation, and then ask your questions.

        **Image:** Start an image prompt with `IMAGE`.
        """)

        gr.ChatInterface(
            fn=chatbot,
            multimodal=True,
            chatbot=gr.Chatbot(height=550),
            textbox=gr.MultimodalTextbox(
                placeholder="Message AI, upload audio or PDF...",
                sources=["microphone", "upload"],
                file_types=[
                    "audio",
                    ".pdf"
                ],
                file_count="multiple",
                show_label=False
            ),
            additional_inputs=[user_session],
            examples=[
                ["Explain artificial intelligence", None],
                ["What is Python programming?", None],
                ["IMAGE A futuristic AI robot in a cyberpunk city", None]
            ]
        )

    # SHOW SIGNUP
    show_signup.click(
        fn=lambda: (
            gr.update(visible=False),
            gr.update(visible=True)
        ),
        outputs=[login_section, signup_section]
    )

    # SHOW LOGIN
    show_login.click(
        fn=lambda: (
            gr.update(visible=True),
            gr.update(visible=False)
        ),
        outputs=[login_section, signup_section]
    )

    # SIGNUP
    signup_button.click(
        fn=create_account,
        inputs=[signup_username, signup_password],
        outputs=[login_section, signup_section, auth_status]
    )

    # LOGIN
    login_button.click(
        fn=authenticate,
        inputs=[login_username, login_password],
        outputs=[
            user_session,
            auth_section,
            app_section,
            auth_status
        ]
    )

    # LOGOUT
    logout_button.click(
        fn=logout,
        outputs=[
            user_session,
            auth_section,
            app_section,
            auth_status
        ]
    )


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":
    demo.queue().launch(
        theme=gr.themes.Soft()
    )
