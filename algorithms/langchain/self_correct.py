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

class LangchainAugmenter(Augmenter):
    @ragoo.make
    def make_final_gen_prompt(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        contexts = states['docs']
        queries = [q.content for q in states['queries']]
        if isinstance(queries, str):
            queries = [queries]
        if len(queries) != len(contexts):
            raise ValueError("Queries and context must have the same length")
        prompt = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
        Question: {question} 
        Context: {context} 
        Answer:"""
        return {
            "queries" : [prompt.format(question=q, context=c, **kwargs) for q, c in zip(queries, contexts)]
        }


    @ragoo.make
    def make_grader_prompt(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[PromptValue]:
        
        system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
        If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
        grade_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system),
                ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
            ]
        )
        
        queries = states['queries']
        documents = states['docs']
        if len(queries) != len(documents):
            raise ValueError("Queries and documents must have the same length")
        grader_prompts = [grade_prompt.format_prompt(document=document, question=query) for query, document in zip(queries, documents)]
        return {
            'grader_prompts': grader_prompts,
            'queries': queries,
            'docs': documents,
        }
    
    @ragoo.make
    def extract_grader_output(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        grader_outputs = states['grader_outputs']
        queries = states['queries']
        docs = states['docs']
        
        queries_to_improve = [True if 'yes' in g.content.lower() else False for g in grader_outputs]
        return {
            'queries_to_improve': queries_to_improve,
            'queries': queries,
            'docs': docs,
        }
        
    
    @ragoo.make
    def make_transform_query_prompt(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> str:
        queries = states['queries']
        queries_to_improve = states['queries_to_improve']
        docs = states['docs']
        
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
        
        if isinstance(queries, str):
            queries = [queries]
        return {
            'transformed_prompts' : [re_write_prompt.format(question=q, **kwargs) for q in queries],
            'queries_to_improve': queries_to_improve,
            'docs': docs,
        }
    
    @ragoo.make
    def update_docs_with_web_search(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        web_search_results = states['search_results']
        queries = states['queries']
        docs = states['docs']
        
        if web_search_results is None or len(web_search_results) <= 0:
            return docs
        if len(docs) != len(web_search_results):
            raise ValueError("Docs and web search results must have the same length")
        for doc, web_search_result in zip(docs, web_search_results):
            web_results = "\n".join([w["snippet"] for w in web_search_result])
            web_results = Document(page_content=web_results)
            doc.append(web_results)
        return {
            'docs': docs,
            'queries': queries,
        }

class TransformChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def transform_query(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
        # queries: Union[str | List[str]],
    ) -> List[Tuple[str, bool]]:
        transformed_prompts = states['transformed_prompts']
        queries_to_improve = states['queries_to_improve']
        docs = states['docs']
        
        if isinstance(transformed_prompts, str):
            transformed_prompts = [transformed_prompts]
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
        new_queries = []
        do_web_search = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Create a list of query-improvement pairs
            query_pairs = list(zip(transformed_prompts, queries_to_improve))
            
            # Process all queries in parallel and collect results
            futures = [executor.submit(process_query, self, pair) for pair in query_pairs]
            for future in concurrent.futures.as_completed(futures):
                new_queries.append(future.result()["new_query"]) 
                do_web_search.append(future.result()["do_web_search"])
        return {
            "new_queries" : new_queries,
            "do_web_search": do_web_search,
            "docs" : docs,
        }
    
    
class GenChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def generate(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any]
    ) -> BaseMessage:
        queries = states['queries']
        return {'outputs' : self.llm.batch(queries, *args, **kwargs)}


class MyDuckDuckSearchResults(LangchainDuckDuckGoSearchResults):
    @ragoo.make
    def search(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[List[Mapping[str, Any]]]:
        new_queries = states['new_queries']
        do_web_search = states['do_web_search']
        docs = states['docs']
        
        # Process web search for each query stats in parallel
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Define a helper function to process a single query
            def process_single_query(new_query, do_search: bool):
                better_query = new_query.content
                if do_search:
                    try:
                        return self.web_search_tool.invoke(better_query)
                    except Exception as e:
                        print("Error in web search:", e)
                        return None
                else:
                    return None
            
            # Submit all queries to the thread pool
            futures = [executor.submit(process_single_query, new_query, do_search) for new_query, do_search in zip(new_queries, do_web_search)]
            
            # Collect results in the order they complete
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        return {
            'search_results': results,
            'queries': new_queries,
            'docs': docs,
        }
