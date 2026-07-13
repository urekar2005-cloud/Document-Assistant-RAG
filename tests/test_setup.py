import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if api_key:
    print(f"✅ API key loaded successfully! Length: {len(api_key)} characters")
    print(f"Starts with: {api_key[:6]}...")
else:
    print("❌ API key not found. Check your .env file.")

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
import faiss
import streamlit

print("✅ All packages imported successfully!")

llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=api_key)
response = llm.invoke("Say hello in one short sentence.")
print("Groq response:", response.content)