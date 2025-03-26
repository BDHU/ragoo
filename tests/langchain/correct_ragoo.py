from typing import List, Any, Union, Tuple, Mapping
import concurrent.futures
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
from langchain_core.prompt_values import PromptValue


import sys, os
sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo
from ragoo.rag.langchain.vectorstores.chroma import LangchainChromaConfig, LangchainChroma
from ragoo.rag.langchain.embeddings.ollama import OllamaEmbeddingsConfig
from ragoo.rag.langchain.llms.chat_models import LangchainChatOpenAI
from ragoo import Augmenter
from ragoo.rag.langchain.tools.ddg_search.tool import LangchainDuckDuckGoSearchResults
from typing import List, Tuple, Dict, Any


class LangchainAugmenter(Augmenter):
    @ragoo.make
    def make_final_gen_prompt(
        self,
        prompt: Any,
        queries: Union[str | List[str]],
        contexts: List[List[Document]],
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        if isinstance(queries, str):
            queries = [queries]
        if len(queries) != len(contexts):
            raise ValueError("Queries and context must have the same length")
        return [prompt.format(question=q, context=c, **kwargs) for q, c in zip(queries, contexts)]
        # return prompt.format(**kwargs)
    
    @ragoo.make
    def get_better_queries(
        self,
        query_stats: Union[Mapping[str, Any] | List[Mapping[str, Any]]]
    ) -> List[str]:
        if isinstance(query_stats, dict):
            query_stats = [query_stats]
            
        return [query["new_query"].content for query in query_stats]
        
    
    @ragoo.make
    def make_grader_prompt(
        self,
        prompt: ChatPromptTemplate,
        queries: List[str],
        documents: List[List[Document]],
    ) -> List[PromptValue]:
        if len(queries) != len(documents):
            raise ValueError("Queries and documents must have the same length")
        return [prompt.format_prompt(document=document, question=query) for query, document in zip(queries, documents)]
    
    @ragoo.make
    def extract_grader_output(self, grader_output: List[str]) -> List[str]:
        return [True if 'yes' in g.content.lower() else False for g in grader_output]
    
    @ragoo.make
    def make_transform_query_prompt(self, prompt: Any, queries: Union[str | List[str]], **kwargs) -> str:
        if isinstance(queries, str):
            queries = [queries]
        return [prompt.format(question=q, **kwargs) for q in queries]
    
    @ragoo.make
    def update_docs_with_web_search(
        self,
        docs: List[List[Document]],
        web_search_results: List[List[Mapping[str, Any]]],
    ) -> List[str]:
        if web_search_results is None or len(web_search_results) <= 0:
            return docs
        if len(docs) != len(web_search_results):
            raise ValueError("Docs and web search results must have the same length")
        for doc, web_search_result in zip(docs, web_search_results):
            web_results = "\n".join([w["snippet"] for w in web_search_result])
            web_results = Document(page_content=web_results)
            doc.append(web_results)
        # web_results = "\n".join([w["snippet"] for w in web_search_results])
        # web_results = Document(page_content=web_results)
        # docs.append(web_results)
        return docs

class TransformChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def transform_query(
        self,
        queries: Union[str | List[str]],
        queries_to_improve: Union[bool | List[bool]]
    ) -> List[Tuple[str, bool]]:
        if isinstance(queries, str):
            queries = [queries]
        if isinstance(queries_to_improve, bool):
            queries_to_improve = [queries_to_improve]
        
        # Process a single query with its improvement flag
        def process_query(self, query_info: Tuple[str, bool]):
            query, need_better_query = query_info
            
            if need_better_query:
                better_query = self.llm.invoke(query)
                do_web_search = True
            else:
                better_query = query
                do_web_search = False
            
            return {"new_query": better_query, "do_web_search": do_web_search}

        # Handle multiple queries in parallel
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Create a list of query-improvement pairs
            query_pairs = list(zip(queries, queries_to_improve))
            
            # Process all queries in parallel and collect results
            futures = [executor.submit(process_query, self, pair) for pair in query_pairs]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        return results
    
class GenChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def generate(self, *args: Any, **kwargs: Mapping[str, Any]) -> BaseMessage:
        return self.llm.batch(*args, **kwargs)


class MyDuckDuckSearchResults(LangchainDuckDuckGoSearchResults):
    @ragoo.make
    def search(
        self,
        query_stats: Union[Mapping[str, Any] | List[Mapping[str, Any]]],
    ) -> List[List[Mapping[str, Any]]]:
        if isinstance(query_stats, dict):
            query_stats = [query_stats]
        
        # Process web search for each query stats in parallel
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Define a helper function to process a single query
            def process_single_query(query_stat):
                do_web_search = query_stat["do_web_search"]
                better_query = query_stat["new_query"].content
                if do_web_search:
                    try:
                        return self.web_search_tool.invoke(better_query)
                    except Exception as e:
                        print("Error in web search:", e)
                        return None
                else:
                    return None
            
            # Submit all queries to the thread pool
            futures = [executor.submit(process_single_query, stat) for stat in query_stats]
            
            # Collect results in the order they complete
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        return results


def run():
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
    
    augmenter = LangchainAugmenter()

    ################################################################################
    questions = ['agent memory', 'chain of thought']
    docs = langchain_chroma.invoke(queries=questions)
    

    system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
        If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ]
    )
    
    batched_grader_prompt = augmenter.make_grader_prompt(prompt=grade_prompt, queries=questions, documents=docs)
        
    inference_server_url = "http://localhost:8000/v1"
    llm = LangchainChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    openai_api_base=inference_server_url,
                    temperature=0.6)

    inference_server_url = "http://localhost:8000/v1"
    transform_llm = TransformChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    openai_api_base=inference_server_url,
                    temperature=0.6)

    inference_server_url = "http://localhost:8000/v1"
    gen_llm = GenChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    openai_api_base=inference_server_url,
                    temperature=0.6)
    
    results = llm.batch(batched_grader_prompt)
    queries_to_improve = augmenter.extract_grader_output(results)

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

    transform_prompts = augmenter.make_transform_query_prompt(prompt=re_write_prompt, queries=questions)
    better_query_stats = transform_llm.transform_query(queries=transform_prompts, queries_to_improve=queries_to_improve)
    web_results = web_search_tool.search(query_stats=better_query_stats)
    docs = augmenter.update_docs_with_web_search(docs=docs, web_search_results=web_results)
    prompt = hub.pull("rlm/rag-prompt")
    better_queries = augmenter.get_better_queries(query_stats=better_query_stats)
    final_prompt = augmenter.make_final_gen_prompt(prompt=prompt, queries=better_queries, contexts=docs)
    output = gen_llm.generate(final_prompt)
    return output

if __name__ == "__main__":
    result = run()
    print(result)
    rag_calling = ragoo.get_rag(result)
    
    import orchestration.orchestrator as orchestrator
    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/workspace/.cond_fluid && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/hipporag/config.json",
        server_script=server_script,
    )