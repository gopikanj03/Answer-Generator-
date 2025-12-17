from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import os

os.environ["GROQ_API_KEY"]

pdf_path = "data/document.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)


query = input("\nAsk a question: ")


retrieved_docs = vector_db.similarity_search(query, k=3)

print("\nRetrieved Context:\n")
for i, doc in enumerate(retrieved_docs):
    print(f"Chunk {i+1}:\n{doc.page_content}\n")


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

context = "\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""
Hey Llama! Answer the question using ONLY the context below. The answer should be in 100-250 words.
### NO PREAMBLE OR ENDING SENTENCE IS REQUIRED. JUST THE ANSWER IS ENOUGH.
Context:
{context}

Question:
{query}
"""

response = llm.invoke([HumanMessage(content=prompt)])

print("\n Final Answer:\n")
print(response.content)
