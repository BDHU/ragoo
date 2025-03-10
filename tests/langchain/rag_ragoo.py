import bs4
from langchain import hub
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict

import sys, os
sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo
from ragoo import Augmenter
from ragoo.rag.langchain.vectorstores.in_memory import LangchainInMemoryVectorStore, LangchainInMemoryVectorStoreConfig
from ragoo.rag.langchain.llms.vllm import LangchainVLLM

llm = LangchainVLLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    trust_remote_code=True,  # mandatory for hf models
    max_new_tokens=128,
    top_k=10,
    top_p=0.95,
    temperature=0.8,
)

# Load and chunk contents of the blog
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

vector_config = LangchainInMemoryVectorStoreConfig(
    embedding_model="mxbai-embed-large",
    backend="ollama",
)

vector_store = LangchainInMemoryVectorStore(vector_config)
_ = vector_store.add_documents(documents=all_splits)

# Define state for application
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str
    
@ragoo.make
def format_docs(self, query, state: State, prompt):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke({"question": query["question"], "context": docs_content})
    # print(messages)
    return messages

Augmenter.format_docs = format_docs
augmenter = Augmenter()

# Define prompt for question-answering
prompt = hub.pull("rlm/rag-prompt")


query = {"question": "What is Task Decomposition?"}
contexts = vector_store.similarity_search(query["question"])
msgs = augmenter.format_docs(query, contexts, prompt)
response = llm.invoke(msgs)
print("------------------------")
print(response)