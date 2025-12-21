from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import os

os.environ["GROQ_API_KEY"]
pdf_path = "data/document.pdf"
db_path = "chroma_db"

# 1. Initialize the Embedding Model (Needed for both loading and creating)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. SMART DATABASE LOGIC: Load existing or Create new
# This prevents the "Duplicate Chunks" issue by only running the process once
if os.path.exists(db_path):
    
    vector_db = Chroma(
        persist_directory=db_path, 
        embedding_function=embedding_model
    )
else:
    
    # Load and Split PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)

    # Create the database and save it to the folder
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=db_path
    )
    

# 3. Retrieval
query = input("\nAsk a question: ")

# Search for the top 3 chunks
retrieved_docs = vector_db.similarity_search(query, k=3)

print("\nRetrieved Context:\n")
for i, doc in enumerate(retrieved_docs):
    print(f"Chunk {i+1}:\n{doc.page_content}\n")

# 4. LLM Generation
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

context = "\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""
Hey Llama! Answer the question using ONLY the context below. The answer should be in 100-250 words.
### If there is no context, you should say I don't know. Don't provide any other answers or answers of your own.
### NO PREAMBLE OR ENDING SENTENCE IS REQUIRED. JUST THE ANSWER IS ENOUGH.
Context:
{context}

Question:
{query}
"""

# Check if we have context before calling LLM
if context.strip():
    response = llm.invoke([HumanMessage(content=prompt)])
    print("\n Final Answer:\n")
    print(response.content)
else:
    print("\nNo relevant context was found to answer the question.")