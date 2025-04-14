from typing import List
import time
from typing_extensions import TypedDict

from langchain_community.tools.tavily_search import TavilySearchResults



from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import BingSearchAPIWrapper


urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

# Add to vectorDB
embedder = OllamaEmbeddings(model="mxbai-embed-large")
vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=embedder,
)

retriever = vectorstore.as_retriever()


from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
# from langchain_community.llms.vllm import VLLM, VLLMOpenAI

from pydantic import BaseModel, Field


# Data model
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


# LLM with function call
inference_server_url = "http://mew1:8002/v1"
llm = ChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 max_tokens=512,
                 temperature=0)
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# Prompt
system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader

question = "agent memory"
docs = retriever.invoke(question)
doc_txt = docs[1].page_content
print(retrieval_grader.invoke({"question": question, "document": doc_txt}))



from langchain import hub
from langchain_core.output_parsers import StrOutputParser

# Prompt
prompt = hub.pull("rlm/rag-prompt")

# LLM
inference_server_url = "http://mew1:8000/v1"
llm = ChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 max_tokens=512,
                 temperature=0)



# Chain
rag_chain = prompt | llm | StrOutputParser()
inference_server_url = "http://mew1:8001/v1"
llm = ChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 max_tokens=512,
                 temperature=0)

# Prompt
system = """You a question re-writer that converts an input question to a better version that is optimized \n 
for web search. Look at the input and try to reason about the underlying semantic intent / meaning but don't output the reasoning process. Simply provide the revised question."""
re_write_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Here is the initial question: \n\n {question} \n Formulate an improved question.",
        ),
    ]
)

question_rewriter = re_write_prompt | llm | StrOutputParser()

#######################################################



# web_search_tool = TavilySearchResults(k=3)
# web_search_tool = BingSearchResults(api_wrapper=BingSearchAPIWrapper(bing_subscription_key='<your subscription key>', bing_search_url='https://api.bing.microsoft.com/v7.0/search', k=3))
web_search_tool = DuckDuckGoSearchResults(max_results=3, output_format="list")

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """

    question: str
    generation: str
    web_search: str
    documents: List[str]
    
from langchain.schema import Document


def retrieve(state):
    start = time.monotonic()
    """
    Retrieve documents

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    # print("---RETRIEVE---")
    question = state["question"]

    # Retrieval
    documents = retriever.invoke(question)
    print(f"Retrieval time: {time.monotonic() - start:.2f} seconds")
    return {"documents": documents, "question": question}


def generate(state):
    """
    Generate answer

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    # print("---GENERATE---")
    start = time.monotonic()
    question = state["question"]
    documents = state["documents"]

    # RAG generation
    generation = rag_chain.invoke({"context": documents, "question": question})
    print("results ------------------")
    print(f"Generation time: {time.monotonic() - start:.2f} seconds")
    # print(generation)
    return {"documents": documents, "question": question, "generation": generation}


def grade_documents(state):
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """

    # print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    start = time.monotonic()
    question = state["question"]
    documents = state["documents"]

    # Score each doc
    filtered_docs = []
    web_search = "No"
    for d in documents:
        try:
            score = retrieval_grader.invoke(
                {"question": question, "document": d.page_content}
            )
            grade = score.binary_score
            if grade == "yes":
                # print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(d)
            else:
                # print("---GRADE: DOCUMENT NOT RELEVANT---")
                web_search = "Yes"
                continue
        except Exception as e:
            print(e)
            continue
    print(f"Grading time: {time.monotonic() - start:.2f} seconds")
    return {"documents": filtered_docs, "question": question, "web_search": web_search}


def transform_query(state):
    """
    Transform the query to produce a better question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates question key with a re-phrased question
    """

    # print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    start = time.monotonic()
    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    print(f"Transform query time: {time.monotonic() - start:.2f} seconds")
    return {"documents": documents, "question": better_question}


def web_search(state):
    start = time.monotonic()
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """

    # print("---WEB SEARCH---")
    question = state["question"]
    documents = state["documents"]

    try:
        docs = web_search_tool.invoke(question)
        # # web_results = '\n'.join("bogus text")
        web_results = "\n".join([d["snippet"] for d in docs])
        web_results = Document(page_content=web_results)
    except Exception as e:
        web_results = Document(page_content="this is just a test")
    documents.append(web_results)
    print(f"Web search time: {time.monotonic() - start:.2f} seconds")
    return {"documents": documents, "question": question}




def decide_to_generate(state):
    """
    Determines whether to generate an answer, or re-generate a question.

    Args:
        state (dict): The current graph state

    Returns:
        str: Binary decision for next node to call
    """

    # print("---ASSESS GRADED DOCUMENTS---")
    state["question"]
    web_search = state["web_search"]
    state["documents"]

    if web_search == "Yes":
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        # print(
        #     "---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, TRANSFORM QUERY---"
        # )
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        # print("---DECISION: GENERATE---")
        return "generate"

### Edges

from langgraph.graph import END, StateGraph, START

workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("retrieve", retrieve)  # retrieve
workflow.add_node("grade_documents", grade_documents)  # grade documents
workflow.add_node("generate", generate)  # generatae
workflow.add_node("transform_query", transform_query)  # transform_query
workflow.add_node("web_search_node", web_search)  # web search

# Build graph
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
# workflow.add_edge("grade_documents", "transform_query")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()

from pprint import pprint
inputs = {"question": "agent memory?"}
for output in app.stream(inputs):
    for key, value in output.items():
        # Node
        pprint(f"Node '{key}':")
        # Optional: print full state at each node
        # pprint.pprint(value["keys"], indent=2, width=80, depth=None)
    print("\n---\n")

# Final generation
pprint(value["generation"])

# load dataset
from datasets import load_dataset
import random
import time
import os, sys
sys.path.append(os.environ['WORKSPACE_DIR'])
from data.dataloader import DataLoader
from concurrent.futures import ThreadPoolExecutor
class LangchainLoader(DataLoader):
    def post_process(self, batch):
        conv = batch['conversation']
        batch = [{'question': c[0]['content']} for c in conv]
        return batch

def get_tokens_per_sec(tokens, time):
    return tokens / time

import asyncio
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
dataloader = LangchainLoader(dataset_name="lmsys/lmsys-chat-1m", split="train[:70000]", trust_remote_code=True, default_batch=1)
dataloader.set_interval(1)
dataloader.set_batch_size(1)

async def async_run(question, app):
    output = await app.ainvoke(question)
    return output
total_completed_tokens = 0
start = time.monotonic()
async def run_async_tasks():
    collect_generations = []
    for b_id, batch in enumerate(dataloader):
        # query = batch[0]
        # collect_generations = []
        for query in batch:
            print(query)
            # output = app.batch(query)
            output = async_run(query, app)
            collect_generations.append(output)
        if b_id >= 8:
            break
    results = await asyncio.gather(*collect_generations)
    return results

results = asyncio.run(run_async_tasks())
for r in results:
    total_completed_tokens += len(tokenizer(r['generation']).get('input_ids'))
end = time.monotonic()
print(f"Total time: {end - start:.2f} seconds")
print(f"Tokens per second: {total_completed_tokens / (end - start):.2f}")
print(f"Seconds per token: {(end - start) / total_completed_tokens:.2f}")

# trial = 1
# batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
# for batch_size in batch_sizes:
#     dataloader.set_batch_size(new_batch_size=batch_size)
#     collect_generations = []
#     total_tokens_per_sec = []
#     for i in range(trial):
#         batch = next(dataloader)
        
#         batch_time_start = time.time()
#         for b in batch:
#             output = app.invoke(b)
#             for o in output:
#                 collect_generations.append(o['generation'])
#         # output = app.batch(batch)
#         # for o in output:
#         #     collect_generations.append(o['generation'])
#         batch_time_end = time.time()
#         batch_time = batch_time_end - batch_time_start
#         with ThreadPoolExecutor() as executor:
#             tokens = list(executor.map(tokenizer.tokenize, collect_generations))
#         num_tokens = sum([len(t) for t in tokens])
#         tokens_per_sec = get_tokens_per_sec(num_tokens, batch_time)
#         total_tokens_per_sec.append(tokens_per_sec)
#         print(f"Batch size: {batch_size}, Tokens per second: {tokens_per_sec:.2f}")
#     collect_generations = []
#     print("----------------------------")
#     print(f"Batch size: {batch_size}")
#     print(f"Tokens per second: {tokens_per_sec:.2f}")