# -------------------------------
# Imports
# -------------------------------
import os
import re
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings

from langchain_pinecone import PineconeVectorStore
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI

from pinecone import Pinecone
from pinecone import ServerlessSpec


# -------------------------------
# 1. Load PDF Files
# -------------------------------
def load_pdf_files(data_path):
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents


# -------------------------------
# 2. Split Documents (improved chunking)
# -------------------------------
def text_split(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    texts = text_splitter.split_documents(documents)
    return texts


# -------------------------------
# 3. Download Embeddings
# -------------------------------
def download_embeddings():
    # FastEmbed uses a lightweight ONNX runtime (~67MB model, no PyTorch).
    # Works on Render free tier (512MB RAM).
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return embeddings


# -------------------------------
# 4. Setup Pinecone
# -------------------------------
def setup_pinecone(index_name, embedding):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    if index_name not in [idx.name for idx in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    vector_store = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embedding
    )

    return vector_store


# -------------------------------
# 5. Load LLM (Google Gemini)
# -------------------------------


def load_llm():
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if groq_key:
        return load_groq_llm(groq_key)

    model_name = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.4,
        max_tokens=1024,
        max_retries=1,
        request_timeout=45,
        extra_body={"reasoning": {"enabled": False}},
    )
    return llm


def load_groq_llm(api_key: str):
    """Create a Groq-backed ChatOpenAI client using a user-supplied Groq API key."""
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base="https://api.groq.com/openai/v1",
        temperature=0.4,
        max_tokens=1024,
        max_retries=1,
        request_timeout=45,
        extra_body={"reasoning_effort": "low"},
    )

# -------------------------------
# 6. Create RAG Chain (specialized for CT / pulmonary nodules)
# -------------------------------

MAX_CHARS_PER_CHUNK = 1000

_STOPWORDS = {
    "what", "is", "are", "the", "and", "or", "of", "to", "in", "for",
    "how", "does", "do", "a", "an", "with", "on", "used", "mean",
    "between", "vs", "from", "by", "when", "why", "its", "they", "can", "be",
}

MEDICAL_PROMPT_TEMPLATE = """You are a friendly, knowledgeable medical AI assistant. Your knowledge comes from comprehensive medical literature and textbooks.

BEHAVIOR RULES:

1. **Casual greetings** ("hi", "hello", "how are you", etc.): Respond naturally and briefly like a friendly assistant. Example: "Hello! How can I help you today? Feel free to ask me any health or medical questions."
2. **Medical questions**: Base your answer strictly on the retrieved context below. Summarize the relevant clinical facts accurately without inventing or adding outside statistics, diagnostic criteria, or unverified claims not supported by the retrieved context. If the retrieved context only covers part of the question, clearly answer what the literature supports and note what is not detailed in the provided excerpt.
3. **Non-medical, non-greeting inputs**: Politely steer back toward health topics in one short sentence.
4. Keep responses concise, well-structured, and easy to understand. Do NOT show your reasoning or thinking steps.
5. For medical answers only: add a brief disclaimer that responses are informational and not a substitute for professional advice.
6. **Follow-up questions**: If the user refers to something mentioned earlier (e.g., "the above", "that condition", "those vegetables"), use the conversation history below to understand what they mean.

Previous conversation:
{chat_history}

Context from medical literature:
{context}

User:
{input}

Assistant:"""


def retrieve_with_rerank(vector_store, query, k=3, fetch_k=10):
    """Retrieve dense candidates and rerank using lexical overlap and noise filtering."""
    for attempt in range(2):
        try:
            results = vector_store.similarity_search_with_score(query, k=fetch_k)
            break
        except Exception:
            if attempt == 1:
                raise
    terms = [t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in _STOPWORDS]
    scored = []
    for doc, vec_score in results:
        text_lower = doc.page_content.lower()
        is_reference_noise = (
            "resources\nbooks" in text_lower
            or "periodicals\n" in text_lower[:250]
            or "organizations\n" in text_lower[:250]
        )
        noise_penalty = 0.08 if is_reference_noise else 0.0
        if terms:
            hits = sum(1 for t in terms if t in text_lower)
            freq_bonus = sum(min(text_lower.count(t), 3) for t in terms) / (3.0 * len(terms))
            lex_score = (hits / len(terms)) * 0.7 + freq_bonus * 0.3
        else:
            lex_score = 0.0
        combined = float(vec_score) + 0.25 * lex_score - noise_penalty
        scored.append((combined, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:k]]


def format_docs(docs, max_chars=MAX_CHARS_PER_CHUNK):
    """Format retrieved docs into a single string, preserving full chunk boundaries."""
    parts = []
    for doc in docs:
        content = doc.page_content
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        parts.append(content)
    return "\n\n".join(parts)


def create_rag_chain(vector_store, llm):

    prompt = PromptTemplate(
        template=MEDICAL_PROMPT_TEMPLATE,
        input_variables=["context", "input", "chat_history"]
    )

    # Build a manual chain that correctly passes ALL three keys to the prompt.
    # create_retrieval_chain only forwards {input} and {context}, dropping
    # {chat_history} — which causes a KeyError in the PromptTemplate.
    def run_rag(inputs: dict) -> dict:
        query = inputs["input"]
        chat_history = inputs.get("chat_history", "")

        # Retrieve and rerank relevant docs
        docs = retrieve_with_rerank(vector_store, query, k=3, fetch_k=10)
        context_str = format_docs(docs)

        # Build and invoke the prompt → LLM (allow per-request LLM override)
        filled_prompt = prompt.format(
            input=query,
            context=context_str,
            chat_history=chat_history
        )
        active_llm = inputs.get("llm") or llm
        result = active_llm.invoke(filled_prompt)

        # result is an AIMessage; extract text
        answer = result.content if hasattr(result, "content") else str(result)
        if not answer and hasattr(result, "additional_kwargs"):
            answer = result.additional_kwargs.get("reasoning", "")
        if not answer:
            answer = "I'm sorry, I was unable to generate a detailed response for that question. Please try rephrasing."
        return {"answer": answer, "context": docs}

    return RunnableLambda(run_rag)
