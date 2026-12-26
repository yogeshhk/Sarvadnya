# rag.py
import os
import pandas as pd
# from dotenv import load_dotenv

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore # Corrected import
import chromadb

# # Load environment variables at the module level if needed by LlamaIndex settings early
# load_dotenv()

class RAGSystem:
    def __init__(self,
                 embed_model_name="sentence-transformers/all-MiniLM-L6-v2",
                 llm_model_name=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"),
                 chunk_size=512,
                 top_k=3,
                 db_path="./db/chroma_db_excel_poc_class",
                 collection_name="my_excel_rag_collection_class"):
        """
        Initializes the RAG system with specified configurations.
        """
        self.embed_model_name = embed_model_name
        self.llm_model_name = llm_model_name
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.db_path = db_path
        self.collection_name = collection_name

        self._configure_llamaindex()
        self.index = None # Will be loaded or created

    def _configure_llamaindex(self):
        """Configures LlamaIndex global settings."""
        Settings.embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name, device="cpu")
        # Local model served by LM Studio
        Settings.llm = OpenAILike(
            model=self.llm_model_name,
            api_base=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
            api_key="lm-studio",
            is_chat_model=True,
            context_window=8192,
            max_tokens=2048,  # reasoning models spend part of this before the answer
            timeout=600,
        )
        Settings.chunk_size = self.chunk_size
        # Settings.node_parser = SentenceSplitter(chunk_size=self.chunk_size) # Alternative

    def _load_data_from_excel(self, file_path):
        """Loads data from a single Excel file."""
        try:
            df = pd.read_excel(file_path)
            if "English Query" not in df.columns or "Response" not in df.columns:
                print(f"Warning: Excel file {file_path} must contain 'English Query' and 'Response' columns. Skipping this file.")
                return []
            
            documents = []
            for _, row in df.iterrows():
                query = str(row["English Query"])
                response = str(row["Response"])
                doc = Document(
                    text=query,
                    metadata={
                        "response": response,
                        "filename": os.path.basename(file_path)
                    },
                    # Only the query is embedded; the answer travels as metadata
                    excluded_embed_metadata_keys=["response", "filename"]
                )
                documents.append(doc)
            return documents
        except FileNotFoundError:
            print(f"Error: File not found at {file_path}")
            return []
        except Exception as e:
            print(f"Error loading data from {file_path}: {e}")
            return []

    def load_and_index_data(self, file_paths: list):
        """
        Loads data from a list of Excel file paths and builds/loads the vector index.
        Returns a message about the outcome.
        """
        all_documents = []
        for file_path in file_paths:
            print(f"Loading data from: {file_path}")
            documents = self._load_data_from_excel(file_path)
            all_documents.extend(documents)

        if not all_documents:
            message = "No valid documents found in the provided files. Index not built/updated."
            print(message)
            # Try to load existing index if no new documents are provided
            if not self.index:
                 self._load_existing_index()
            return message, 0, 0


        # Rebuild the collection from these files, so that it is saved and never holds a pair twice.
        # To keep earlier data, process all the files together.
        os.makedirs(self.db_path, exist_ok=True)
        db = chromadb.PersistentClient(path=self.db_path)
        try:
            db.delete_collection(name=self.collection_name)
        except Exception:
            pass  # first run: no such collection yet
        try:
            vector_store = ChromaVectorStore(chroma_collection=db.create_collection(name=self.collection_name))
            # Each pair is one node, not split, so the answer in its metadata stays whole
            self.index = VectorStoreIndex(
                nodes=all_documents,
                storage_context=StorageContext.from_defaults(vector_store=vector_store),
            )
            print(f"Built index with {len(all_documents)} documents into collection: {self.collection_name}")
        except Exception as e:
            message = f"Critical error: Could not build the index: {e}"
            print(message)
            self.index = None
            return message, 0, 0

        if self.index:
            message = f"Index built/loaded successfully with {len(all_documents)} new query-response pairs processed."
            if all_documents: # Only count new docs if they were processed
                 return message, len(all_documents), len(file_paths)
            else: # Index was loaded, no new docs
                 # We need a way to count total items in loaded index if desired
                 # For now, report 0 new docs.
                 return "Existing index loaded. No new files processed.", 0, 0
        else:
            message = "Failed to build or load the index."
            print(message)
            return message, 0, 0

    def _load_existing_index(self):
        """Attempts to load an existing index from the configured ChromaDB."""
        try:
            db = chromadb.PersistentClient(path=self.db_path)
            chroma_collection = db.get_collection(name=self.collection_name) # Raises if not found
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            self.index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
            print(f"Successfully loaded existing index from collection: {self.collection_name}")
            # To get the count of items in a loaded Chroma index via LlamaIndex is not straightforward
            # without querying or accessing underlying store details.
            # print(f"Index contains approximately {len(self.index.docstore.docs)} documents.") # This might work
            return True
        except Exception as e: # Catches chromadb.errors.CollectionNotFoundError etc.
            print(f"Could not load existing index for collection '{self.collection_name}': {e}. A new one may be created if data is provided.")
            self.index = None
            return False


    def query_index(self, user_query: str):
        """
        Queries the RAG index.
        """
        if self.index is None:
            return "Index not available. Please load data first.", []

        retriever = self.index.as_retriever(similarity_top_k=self.top_k)
        retrieved_nodes = retriever.retrieve(user_query)

        if not retrieved_nodes:
            return "I couldn't find any relevant information for your query.", []

        context_parts = []
        retrieved_info_for_display = []

        for node_with_score in retrieved_nodes:
            original_query = node_with_score.node.get_text()
            response_from_excel = node_with_score.node.metadata.get("response", "No response found.")
            score = node_with_score.score
            filename = node_with_score.node.metadata.get("filename", "N/A")

            context_parts.append(f"Retrieved Question: {original_query}\nRetrieved Answer: {response_from_excel}\n")
            retrieved_info_for_display.append({
                "matched_query": original_query,
                "response": response_from_excel,
                "score": f"{score:.4f}",
                "source": filename
            })
        
        context_str = "\n---\n".join(context_parts)
        
        prompt_template = f"""
        You are a helpful assistant. Based on the following retrieved information, which consists of question-answer pairs from our knowledge base,
        please answer the user's query.

        If the user's query is very similar to one of the 'Retrieved Questions', prioritize using its corresponding 'Retrieved Answer'.
        If the user's query is broader or requires combining information, synthesize a concise answer from the relevant 'Retrieved Answers'.
        If none of the retrieved information seems directly relevant to the user's query, state that you couldn't find a specific answer in the provided context.

        Retrieved Information:
        {context_str}

        User's Query: {user_query}

        Your Answer:
        """

        try:
            response_llm = Settings.llm.complete(prompt_template)
            final_answer = str(response_llm)
        except Exception as e:
            print(f"Error during LLM completion: {e}")
            final_answer = "Sorry, I encountered an error while generating the response."
        
        return final_answer, retrieved_info_for_display


# --- Main block for testing RAGSystem ---
if __name__ == "__main__":
    print("Testing RAGSystem - Inference Mode...")

    # --- Configuration ---
    DATA_DIR = "./data"
    TEST_DB_PATH = "./db/test_rag_chroma_db_inference" # Use a specific DB for this test
    TEST_COLLECTION_NAME = "test_rag_collection_inference"

    # --- Check for Data Directory and Files ---
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' not found.")
        print("Please create it and place your Excel files (faq_data.xlsx, etc.) inside.")
        exit()

    excel_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith('.xlsx')]

    if not excel_files:
        print(f"Error: No .xlsx files found in the '{DATA_DIR}' directory.")
        exit()

    print(f"Found {len(excel_files)} Excel files in '{DATA_DIR}':")
    for f in excel_files:
        print(f"  - {os.path.basename(f)}")

    # 1. Initialize RAGSystem
    try:
        rag_system = RAGSystem(
            db_path=TEST_DB_PATH,
            collection_name=TEST_COLLECTION_NAME
        )
        print("\nRAGSystem initialized.")
    except ValueError as e:
        print(f"Failed to initialize RAGSystem: {e}")
        exit()

    # 2. Load and Index Data (This will build/load the index)
    print(f"\nAttempting to load and index data from: {DATA_DIR}")
    message, num_docs, num_files = rag_system.load_and_index_data(excel_files)
    print(f"Load and Index Result: {message}")

    if rag_system.index is None:
        print("Index was not created or loaded. Cannot proceed with inference. Exiting test.")
        exit()
    else:
        print("Index is ready for querying.")


    # 3. Test Querying (Inference)
    print("\n--- Testing Inference Queries ---")
    queries_to_test = [
        # FAQ Queries
        "What are your business hours?",
        "How can I reset my password?",
        # Text-to-SQL Queries
        "Show me all users from New York",
        "How many orders were placed last month?",
        # QA Testing Queries
        "How to test user login functionality?",
        "Steps to verify search product feature?",
        # Coding Queries
        "How to write a Python function to read a CSV?",
        "Basic Flask app structure in Python",
        # General/Out-of-Scope Query
        "What's the weather like today?"
    ]

    for q_idx, query in enumerate(queries_to_test):
        print(f"\n--- Query {q_idx+1}: '{query}' ---")
        answer, retrieved = rag_system.query_index(query)
        print(f"🤖 Answer: {answer}")
        if retrieved:
            print("🔍 Retrieved Context:")
            for i, doc_info in enumerate(retrieved):
                print(f"  - Source: {doc_info['source']}, Score: {doc_info['score']}")
                print(f"    Matched Q: {doc_info['matched_query'][:80]}...") # Show snippet
                # print(f"    Retrieved A: {doc_info['response'][:80]}...") # Optionally show answer snippet
        else:
            print("  (No specific documents retrieved)")

    print("\n--- RAGSystem Inference Testing Complete ---")
    print(f"Note: The test database is stored at '{TEST_DB_PATH}'. You might want to remove it manually if not needed.")