from typing import List, Any, Union, Tuple, Mapping

from typing_extensions import TypedDict

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import BaseMessage


from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
# from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import BingSearchAPIWrapper
from langchain import hub
from langchain.schema import Document


import sys, os
sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo
from ragoo.rag.langchain.vectorstores.chroma import LangchainChromaConfig, LangchainChroma
from ragoo.rag.langchain.embeddings.ollama import OllamaEmbeddingsConfig
from ragoo.rag.langchain.llms.chat_models import LangchainChatOpenAI
from ragoo import Augmenter
from ragoo.rag.langchain.tools.ddg_search.tool import LangchainDuckDuckGoSearchResults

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

langchain_chroma_config = LangchainChromaConfig(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding_config=OllamaEmbeddingsConfig(model="mxbai-embed-large"),
    backend="documents",
)
# Add to vectorDB
langchain_chroma = LangchainChroma.from_documents(
    config=langchain_chroma_config,
)

question = "agent memory"
docs = langchain_chroma.invoke(question).get()

################################################################################

system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

class LangchainAugmenter(Augmenter):
    @ragoo.make
    def make_final_gen_prompt(self, prompt: Any, **kwargs) -> str:
        return prompt.format(**kwargs)
    
    @ragoo.make
    def get_better_query(self, query_stats: Tuple[str, bool]) -> str:
        return query_stats["new_query"].content
    
    @ragoo.make
    def make_grader_prompt(self, prompt: ChatPromptTemplate, question: str, documents: List[str]):
        return [prompt.format_prompt(document=document, question=question) for document in documents]
    
    @ragoo.make
    def extract_grader_output(self, grader_output: List[str]) -> List[str]:
        return "yes" in [grader_output[i].content for i in range(len(grader_output))]
    
    @ragoo.make
    def make_transform_query_prompt(self, prompt: Any, **kwargs) -> str:
        return prompt.format(**kwargs)
    
    @ragoo.make
    def update_docs_with_web_search(self, docs: List[Document], web_search_results: List[Mapping]) -> List[str]:
        if web_search_results is None:
            return docs
        web_results = "\n".join([w["snippet"] for w in web_search_results])
        web_results = Document(page_content=web_results)
        docs.append(web_results)
        return docs

class TransformChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def transform_query(self, query: str, need_better_query: bool) -> Tuple[str, bool]:
        if need_better_query:
            better_query = self.llm.invoke(query)
            do_web_search = True
        else:
            better_query = query
            do_web_search = False
        return {"new_query" : better_query, "do_web_search" : do_web_search}
    
class GenChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def generate(self, *args: Any, **kwargs: Mapping[str, Any]) -> BaseMessage:
        return self.llm.invoke(*args, **kwargs)


class MyDuckDuckSearchResults(LangchainDuckDuckGoSearchResults):
    @ragoo.make
    def get_results(self, query_stats: Tuple[str, List[Document]]) -> List[str]:
        do_web_search = query_stats["do_web_search"]
        better_query = query_stats["new_query"].content
        if do_web_search:
            return self.web_search_tool.invoke(better_query)
        else:
            return None

augmenter = LangchainAugmenter()

batched_grader_prompt = augmenter.make_grader_prompt(prompt=grade_prompt, question=question, documents=docs)
    
inference_server_url = "http://localhost:8000/v1"
llm = LangchainChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 temperature=0)
result = llm.batch(batched_grader_prompt)
need_better_query = augmenter.extract_grader_output(result)

inference_server_url = "http://localhost:8000/v1"
transform_llm = TransformChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 temperature=0)

inference_server_url = "http://localhost:8000/v1"
gen_llm = GenChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                 openai_api_key="EMPTY",
                 openai_api_base=inference_server_url,
                 temperature=0)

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

web_search_tool = MyDuckDuckSearchResults(k=3, output_format="list")

transform_prompt = augmenter.make_transform_query_prompt(prompt=re_write_prompt, question=question)
better_query_stats = transform_llm.transform_query(query=transform_prompt, need_better_query=need_better_query)
web_results = web_search_tool.get_results(query_stats=better_query_stats)
docs = augmenter.update_docs_with_web_search(docs=docs, web_search_results=web_results)
prompt = hub.pull("rlm/rag-prompt")
better_query = augmenter.get_better_query(query_stats=better_query_stats)
final_prompt = augmenter.make_final_gen_prompt(prompt=prompt, question=better_query, context=docs)
output = gen_llm.generate(final_prompt)
print(output)