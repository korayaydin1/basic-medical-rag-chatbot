# --- Imports ---
import streamlit as st
import os
import warnings

# --- LangChain & RAG Components ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# --- Data Loading ---
from datasets import load_dataset
import pandas as pd

# Suppress warnings for a cleaner app interface
warnings.filterwarnings('ignore')

# --- Page Configuration (Streamlit) ---
# Set the page title and icon
st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🩺")

# --- Caching Functions (Streamlit) ---
# Use Streamlit's caching to avoid re-running expensive functions
# like loading data, creating embeddings, and building the vector DB.
# '@st.cache_resource' is used for non-serializable objects (like models, DBs).

@st.cache_resource
def load_and_prepare_data():
    """
    Loads the pubmed_qa dataset, processes it, and returns a list
    of LangChain Document objects.
    """
    print("Step 1/4: Loading and preparing data...")
    try:
        # Load the dataset
        dataset = load_dataset("pubmed_qa", "pqa_labeled", split="train")
        df = dataset.to_pandas()

        # Create the knowledge base from unique 'long_answer' texts
        knowledge_texts = df['long_answer'].unique()
        knowledge_base_df = pd.DataFrame({'text': knowledge_texts})

        # Convert to LangChain Document format
        texts = knowledge_base_df['text'].tolist()
        langchain_documents = [Document(page_content=t) for t in texts]
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        split_documents = text_splitter.split_documents(langchain_documents)
        print("Step 1/4: Data loaded and prepared successfully.")
        return split_documents
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_resource
def initialize_vector_db(_split_documents):
    """
    Initializes the embedding model and creates the Chroma vector database.
    Takes the split documents as input.
    """
    if _split_documents is None:
        return None
        
    print("Step 2/4: Initializing local embedding model...")
    try:
        # Initialize the local embedding model
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        print("Step 2/4: Embedding model initialized.")

        print("Step 3/4: Creating Vector Database (ChromaDB)...")
        # Create the vector database in memory
        vector_db = Chroma.from_documents(
            documents=_split_documents,
            embedding=embedding_model
            # Note: We are not persisting to disk for this Streamlit app
            # It will be built in-memory when the app starts.
        )
        print("Step 3/4: Vector Database created successfully.")
        return vector_db
    except Exception as e:
        st.error(f"Error creating vector DB: {e}")
        return None

@st.cache_resource
def create_rag_chain(_vector_db, _api_key):
    """
    Creates the full RAG chain (Retriever, Prompt, LLM).
    Takes the vector DB and Google API Key as input.
    """
    if _vector_db is None or _api_key is None:
        return None

    print("Step 4/4: Creating RAG Chain...")
    try:
        # --- Initialize the Generation Model (LLM) ---
        # We use 'gemini-2.5-flash' for its generous free-tier quota
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            google_api_key=_api_key, 
            temperature=0.3
        )

        # --- Create a Retriever ---
        retriever = _vector_db.as_retriever(search_kwargs={"k": 3})

        # --- Define the Prompt Template ---
        prompt_template_str = """
        **SYSTEM INSTRUCTION:**
        You are a helpful "Medical Information Assistant".
        Your job is to answer the user's question based *only* on the provided context.
        If the context does not contain the answer, state that you cannot find the information
        in your database. Do not use any external knowledge.
        Always provide the answer in the same language as the user's question.

        **CONTEXT:**
        {context}

        **USER'S QUESTION:**
        {question}

        **YOUR ANSWER:**
        """
        prompt = PromptTemplate(
            template=prompt_template_str,
            input_variables=["context", "question"]
        )

        # --- Helper function for formatting ---
        def format_docs(docs):
            return "\n\n---\n\n".join(doc.page_content for doc in docs)

        # --- Define the RAG Chain (using LCEL) ---
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        print("Step 4/4: RAG Chain created successfully.")
        return rag_chain
    except Exception as e:
        st.error(f"Error creating RAG chain: {e}")
        return None

# --- Main Application Logic (Streamlit UI) ---

st.title("🩺 Medical RAG Chatbot")
st.caption("A Generative AI assistant powered by Google Gemini, LangChain, and `pubmed_qa` data.")

# --- 1. Get API Key (Deploy-Ready) ---
# This new logic checks for a Hugging Face Secret first (for deployment)
# and falls back to a text input if no secret is found (for local testing).

google_api_key = None

try:
    # Try to get the API key from Streamlit's (and Hugging Face's) secrets
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (FileNotFoundError, KeyError):
    # If no secret is found, show the sidebar input for local testing
    with st.sidebar:
        st.header("Configuration")
        st.write("Enter your Google API Key to run the app locally.")
        google_api_key = st.text_input("Google API Key", type="password")

# --- Display Disclaimer (Always visible) ---
with st.sidebar:
    st.markdown("---")
    st.subheader("Disclaimer")
    st.warning(
        "**This is a demo project.** The answers are generated by an AI "
        "based on the `pubmed_qa` dataset and **are not medical advice.** "
        "Always consult a qualified healthcare professional."
    )

# --- 2. Check API Key and Initialize Chain ---
rag_chain = None
if google_api_key:
    # Set the API key as an environment variable
    # (This is good practice for some libraries that read from env)
    os.environ["GOOGLE_API_KEY"] = google_api_key
    
    # Load data, build DB, and create chain.
    # Thanks to @st.cache_resource, this only runs ONCE.
    split_docs = load_and_prepare_data()
    vector_db = initialize_vector_db(split_docs)
    rag_chain = create_rag_chain(vector_db, google_api_key)
    
    # Add a success message to the sidebar if the key was loaded
    st.sidebar.success("API Key loaded. Chatbot is active!", icon="✅")
    
else:
    st.info("Please enter your Google API Key in the sidebar to start.")

# --- 3. Chat Interface ---
if rag_chain:
    # Create a text input box for the user's question
    user_question = st.text_input("Ask a question about a medical topic:")

    if user_question:
        # When the user enters a question,
        # display a spinner while processing
        with st.spinner("Searching the medical database and generating an answer..."):
            try:
                # Invoke the RAG chain to get the response
                response = rag_chain.invoke(user_question)
                
                # Display the response
                st.subheader("Answer:")
                st.write(response)
            except Exception as e:
                st.error(f"An error occurred: {e}")
else:
    # This message is shown if the API key is not yet provided
    st.warning("The chatbot is not active. Please provide a valid API key.")
