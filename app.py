"""
Medical Chatbot — Flask Web App
CT Scan & Pulmonary Nodule Detection Specialist
Backend powered by Pinecone + OpenRouter (gpt-oss-120b) + LangChain
"""

import os
import traceback
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# ── Load environment variables ─────────────────────────────────────
load_dotenv()

# ── Import your existing helper functions ──────────────────────────
from src.helper import (
    download_embeddings,
    setup_pinecone,
    load_llm,
    load_groq_llm,
    create_rag_chain
)

# ── Flask App Setup ─────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret")

# ── Load AI Components ONCE (same as CLI initialization) ───────────
print("🔄 Initializing Medical AI System...")

print("🔹 Loading embedding model...")
embedding = download_embeddings()

print("🔹 Connecting to Pinecone...")
vector_store = setup_pinecone(
    index_name="medical-chatbot",
    embedding=embedding
)

print("🔹 Loading LLM (OpenRouter gpt-oss-120b)...")
llm = load_llm()

print("🔹 Building RAG chain...")
rag_chain = create_rag_chain(vector_store, llm)

print("✅ Medical AI System Ready.\n")


# ── Routes ──────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def home():
    """Render chat UI"""
    default_model = "Groq (Default)" if (os.getenv("GROQ_API_KEY") or "").strip() else "Nemotron AI"
    return render_template("index.html", default_model=default_model)


@app.route("/ask", methods=["POST"])
def ask():
    """Handle chat query from frontend"""
    try:
        data = request.get_json(silent=True) or {}
        user_query = data.get("query", "").strip()
        history = data.get("history", [])  # list of {role, content} dicts
        groq_api_key = (data.get("groq_api_key") or "").strip()

        if not user_query:
            return jsonify({"answer": "Please enter a valid query."}), 400

        # Build a readable conversation history string for the prompt
        history_text = ""
        for turn in history:
            role_label = "User" if turn["role"] == "user" else "Assistant"
            history_text += f"{role_label}: {turn['content']}\n"

        # Use user-supplied Groq key if provided; otherwise fall back to default LLM
        invoke_payload = {
            "input": user_query,
            "chat_history": history_text.strip()
        }
        if groq_api_key:
            invoke_payload["llm"] = load_groq_llm(groq_api_key)

        response = rag_chain.invoke(invoke_payload)
        answer = response.get("answer", "No response generated.")

        return jsonify({
            "answer": answer,
            "provider": "Groq" if groq_api_key else "Default"
        })

    except Exception as e:
        # Print full traceback so it appears in Render logs
        print("=== /ask ERROR ===")
        traceback.print_exc()
        print("=== ERROR MSG ===", str(e))
        return jsonify({
            "answer": f"An internal server error occurred: {str(e)}",
            "error": str(e)
        }), 500


# ── Run App ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)