import sys, os
worksapce_dir = '/home/edwardhu/workspace/fluid'
sys.path.append(worksapce_dir)

from bs4 import BeautifulSoup
from llama_index.core import Document
from llama_index.core import Settings
from llama_index.core import SimpleDirectoryReader
from llama_index.core import StorageContext
from llama_index.core import VectorStoreIndex
from llama_index.readers.web import SimpleWebPageReader

from llama_index.vector_stores.chroma import ChromaVectorStore

import chromadb
import re

import fluid
from fluid import Text
from fluid.ops import text_concat
from fluid import VLLM
from llama_index.core import SimpleDirectoryReader, GPTVectorStoreIndex

import google.generativeai as genai

import getpass

gemini_api_key = getpass.getpass('Gemini API Key:')

def create_emb(filename):
    reader = SimpleDirectoryReader(filename)
    index = GPTVectorStoreIndex.from_documents(reader.load_data())
    return index

def read_web(url):
    web_documents = SimpleWebPageReader().load_data(
        [url]
    )
    # Extract the content from the website data document
    html_content = web_documents[0].text
    return html_content

def parse_data(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    # Extract the text from the website data document
    p_tags = soup.findAll('p')
    text_content = ""
    for each in p_tags:
        text_content += each.text + "\n"
    # Convert back to Document format
    documents = [Document(text=text_content)]
    return documents

def init_embedding(model="models/embedding-001"):
    from llama_index.embeddings.gemini import GeminiEmbedding
    gemini_embedding_model = GeminiEmbedding(api_key=gemini_api_key, model_name=model)
    return gemini_embedding_model
    
def init_endpoint(model="models/gemini-1.5-flash"):
    from llama_index.llms.gemini import Gemini
    llm = Gemini(api_key=gemini_api_key, model_name=model)
    return llm

def init_index(llm, embedding_model, documents):
    # Create a client and a new collection
    client = chromadb.PersistentClient(path="./chroma_db")
    chroma_collection = client.get_or_create_collection("quickstart")

    # Create a vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # Create a storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Set Global settings
    Settings.llm = llm
    Settings.embed_model = embedding_model

    # Create an index from the documents and save it to the disk.
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context
    )
    
    return index
     
def test_retriever(query):
    # Load from disk
    load_client = chromadb.PersistentClient(path="./chroma_db")

    # Fetch the collection
    chroma_collection = load_client.get_collection("quickstart")

    # Fetch the vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # Get the index from the vector store
    index = VectorStoreIndex.from_vector_store(
        vector_store
    )

    # Check if the retriever is working by trying to fetch the relevant docs related
    # to the phrase 'MMLU' (Multimodal Machine Learning Understanding).
    # If the length is greater than zero, it means that the retriever is
    # functioning well.
    # You can ask questions about your data using a generic interface called
    # a query engine. You have to use the `as_query_engine` function of the
    # index to create a query engine and use the `query` function of query engine
    # to inquire the index.
    test_query_engine = index.as_query_engine()
    response = test_query_engine.query("MMLU")
    print(response)

def generate_response(query):
        # Load from disk
    load_client = chromadb.PersistentClient(path="./chroma_db")

    # Fetch the collection
    chroma_collection = load_client.get_collection("quickstart")

    # Fetch the vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # Get the index from the vector store
    index = VectorStoreIndex.from_vector_store(
        vector_store
    )
    query_engine = index.as_query_engine()
    
    retrieved_info = query_engine.query(query)
    prompt = f"Using the following information: {retrieved_info}, please answer the question: {query}"
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response

html_content = read_web("https://blog.google/technology/ai/google-gemini-ai/")
documents = parse_data(html_content)
embedding_model = init_embedding()
llm = init_endpoint()
index = init_index(llm, embedding_model, documents)
reponse = generate_response("What is Gemini?").text
print(reponse)