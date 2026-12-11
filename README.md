
# Smart AI Agent with Memory

An AI-powered chatbot built using Python, Streamlit, and Google's Gemini API.

## Features

- **AI Chatbot:** Generates responses using the Gemini API.
- **Conversation Memory:** Saves chat history locally using JSON.
- **PDF Question Answering:** Uploads PDF documents and retrieves relevant information using embeddings.
- **Calculator Tool:** Performs mathematical calculations.
- **Date and Time Tool:** Provides the current system date and time.
- **Semantic Search:** Uses cosine similarity to retrieve relevant document chunks.

## Technologies Used

- Python
- Google Gemini API
- Streamlit
- Google GenAI SDK
- NumPy
- PyPDF
- Python Dotenv

## Project Structure

```text
Module-6-GenAI-Capstone/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
├── memory.json
└── codomax/
```

Note: `.env`, `memory.json`, and the virtual environment are excluded from GitHub through `.gitignore`.

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate into the project:

```bash
cd Module-6-GenAI-Capstone
```

3. Create a virtual environment:

```bash
python -m venv codomax
```

4. Activate it on Windows:

```powershell
.\codomax\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your own Gemini API key.

## Run the Application

```bash
python -m streamlit run main.py
```

## How It Works

The application sends user questions to the Gemini model. It can use conversation history, retrieve relevant information from uploaded PDF documents, and access tools for calculations and date/time queries.

Conversation history is stored locally in `memory.json`. PDF documents and their embeddings need to be processed again after restarting the application.

## Author

Generative AI Capstone Project
