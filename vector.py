from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
import uuid


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "realistic_restaurant_reviews.csv")

df = pd.read_csv(csv_path)


embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# -------- VECTOR DB --------
db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)


vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

# -------- ADD DOCUMENTS (only once) --------
if add_documents:
    documents = []
    ids = []

    for _, row in df.iterrows():
        documents.append(
            Document(
                page_content=f"{row['Title']} {row['Review']}",
                metadata={
                    "rating": row["Rating"],
                    "date": row["Date"]
                }
            )
        )
        ids.append(str(uuid.uuid4()))  # ✅ REAL STRING ID

    vector_store.add_documents(documents=documents, ids=ids)

# -------- RETRIEVER --------
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)
