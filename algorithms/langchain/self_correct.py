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
from ragoo.utils import batch_to_dict, dict_to_batch
from ragoo.utils import ResponseMetadata


def convert_docs_to_wrapper(docs: List[List[Document]]) -> List[List[Mapping[str, Any]]]:
    """
    Convert a list of Langchain Document objects to a list of DocumentWrapper TypedDicts.
    This is used to ensure compatibility with pickle serialization.
    """
    if not docs:
        return []
    
    if isinstance(docs[0], Document):
        # Already in the correct format, return as is
        return [[{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]]
    elif isinstance(docs[0], list):
        # Handle the case where docs is a list of lists (e.g., from a loader)
        result = []
        for doc_list in docs:
            if not isinstance(doc_list, list):
                raise ValueError("Expected a list of lists for documents")
            wrapper_list = []
            for doc in doc_list:
                if not isinstance(doc, Document):
                    raise ValueError("Expected Document type")
                wrapper_list.append({'content': doc.page_content, 'metadata': doc.metadata})
            result.append(wrapper_list)
        
        return result

def convert_wrappers_to_docs(wrappers: List[List[Mapping[str, Any]]]) -> List[List[Document]]:
    """
    Convert a list of DocumentWrapper TypedDicts back to Langchain Document objects.
    This is used to ensure compatibility with the Langchain API.
    """
    if not wrappers:
        return []
    
    result = []
    for wrapper_list in wrappers:
        if not isinstance(wrapper_list, list):
            raise ValueError("Expected a list of lists for document wrappers")
        doc_list = []
        for wrapper in wrapper_list:
            if not isinstance(wrapper, dict) or 'content' not in wrapper:
                raise ValueError("Expected each wrapper to be a dict with 'content'")
            doc_list.append(Document(page_content=wrapper['content'], metadata=wrapper.get('metadata', {})))
        result.append(doc_list)
    
    return result

class LangchainAugmenter(Augmenter):
    
    @ragoo.make
    def process_inputs(
        self,
        queries: Union[str | List[str]],
    ):
        if isinstance(queries, str):
            queries = [queries]
        for q in queries:
            if not isinstance(q, str):
                raise ValueError("Queries must be a list of strings")
        return queries
    
    @ragoo.make
    def make_final_gen_prompt(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        states = batch_to_dict(states, keys=['docs', 'queries'])  # Ensure the states are in dictionary format for consistency
        docs_wrapper = states['docs']
        contexts = convert_wrappers_to_docs(docs_wrapper)
        queries = states['queries']
        if isinstance(queries, str):
            queries = [queries]
        if len(queries) != len(contexts):
            raise ValueError("Queries and context must have the same length")
        prompt = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
        Question: {question} 
        Context: {context} 
        Answer:"""
        return [prompt.format(question=q, context=c, **kwargs) for q, c in zip(queries, contexts)]
    

    @ragoo.make
    def make_grader_prompt(
        self,
        states: List[Any],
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
        
        states = batch_to_dict(states, keys=['queries', 'docs'])  # Ensure the states are in dictionary format for consistency
        queries = states['queries']
        documents_wrapper = states['docs']
        documents = convert_wrappers_to_docs(documents_wrapper)
        if len(queries) != len(documents):
            raise ValueError("Queries and documents must have the same length")
        grader_prompts = [str(grade_prompt.format_prompt(document=document, question=query)) for query, document in zip(queries, documents)]
        results = {
            'grader_prompts': grader_prompts,
            'queries': queries,
            'docs': documents_wrapper,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency
    
    @ragoo.make
    def extract_grader_output(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        states = batch_to_dict(states, keys=['gen_outputs', 'queries', 'docs'])  # Ensure the states are in dictionary format for consistency
        grader_outputs = states['gen_outputs']
        queries = states['queries']
        docs_wrapper = states['docs']
        
        queries_to_improve = [True if 'yes' in g.lower() else False for g in grader_outputs]
        results = {
            'queries_to_improve': queries_to_improve,
            'queries': queries,
            'docs': docs_wrapper,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency
        
    
    @ragoo.make
    def make_transform_query_prompt(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> str:
        states = batch_to_dict(states, keys=['queries', 'queries_to_improve', 'docs'])  # Ensure the states are in dictionary format for consistency
        queries = states['queries']
        queries_to_improve = states['queries_to_improve']
        docs_wrapper = states['docs']
        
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
        results = {
            'transformed_prompts' : [str(re_write_prompt.format(question=q, **kwargs)) for q in queries],
            'queries_to_improve': queries_to_improve,
            'docs': docs_wrapper,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency
    
    @ragoo.make
    def update_docs_with_web_search(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[str]:
        states = batch_to_dict(states, keys=['search_results', 'queries', 'docs'])  # Ensure the states are in dictionary format for consistency
        web_search_results = states['search_results']
        queries = states['queries']
        docs_wrapper = states['docs']
        docs = convert_wrappers_to_docs(docs_wrapper)
        
        if web_search_results is None or len(web_search_results) <= 0:
            return {
                'docs': docs_wrapper,
                'queries': queries,
            }
        if len(docs) != len(web_search_results):
            raise ValueError("Docs and web search results must have the same length")
        for doc, web_search_result in zip(docs, web_search_results):
            if web_search_result is None:
                continue
            web_results = "\n".join([w["snippet"] for w in web_search_result])
            web_results = Document(page_content=web_results)
            doc.append(web_results)
        results = {
            'docs': docs_wrapper,
            'queries': queries,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency

class TransformChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def transform_query(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[Tuple[str, bool]]:
        states = batch_to_dict(states, keys=['transformed_prompts', 'queries_to_improve', 'docs'])  # Ensure the states are in dictionary format for consistency
        transformed_prompts = states['transformed_prompts']
        queries_to_improve = states['queries_to_improve']
        docs_wrapper = states['docs']
        
        if isinstance(transformed_prompts, str):
            transformed_prompts = [transformed_prompts]
        if isinstance(queries_to_improve, bool):
            queries_to_improve = [queries_to_improve]
        
        # Process a single query with its improvement flag
        def process_query(self, query_info: Tuple[str, bool]):
            query, need_better_query = query_info
            
            if need_better_query:
                try:
                    better_query = self.llm.invoke(query).content
                    do_web_search = True
                except:
                    better_query = query
                    do_web_search = False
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
        results = {
            'new_queries' : new_queries,
            'do_web_search': do_web_search,
            'docs' : docs_wrapper,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency
    
    
class GenChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def generate(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any]
    ) -> Mapping[str, str]:
        queries = states
        
        results = self.llm.batch(queries, *args, **kwargs)
        results = [(r.content, ResponseMetadata(prompt_tokens=r.usage_metadata.get('input_tokens'), completion_tokens=r.usage_metadata.get('output_tokens')).__dict__) for r in results]
        return results

    
    @ragoo.make
    def batch(self, states, *args, **kwargs):
        states = batch_to_dict(states, keys=['grader_prompts', 'queries', 'docs'])  # Ensure the states are in dictionary format for consistency
        grader_prompts = states['grader_prompts']
        queries = states['queries']
        docs = states['docs'] if 'docs' in states else None
        try:
            results = self.llm.batch(grader_prompts)
        except Exception as e:
            results = queries
        results = [r.content for r in results]
        results = {
            'gen_outputs': results,
            'queries': queries,
            'docs': docs,
        }
        return dict_to_batch(results)  # Ensure the results are in batch format for consistency
    
class GraderChatOpenAI(GenChatOpenAI):
    """
    This is used so that we can avoid duplicate in computational graphs
    """
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)


class MyDuckDuckSearchResults(LangchainDuckDuckGoSearchResults):
    @ragoo.make
    def search(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[List[Mapping[str, Any]]]:
        states = batch_to_dict(states, keys=['new_queries', 'do_web_search', 'docs'])  # Ensure the states are in dictionary format for consistency
        new_queries = states['new_queries']
        do_web_search = states['do_web_search']
        docs_wrapper = states['docs']
        
        # Process web search for each query stats in parallel
        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Define a helper function to process a single query
            def process_single_query(new_query, do_search: bool):
                better_query = new_query
                if do_search:
                    try:
                        return self.web_search_tool.invoke(better_query)
                    except Exception as e:
                        # print("Error in web search:", e)
                        return None
                else:
                    return None
            
            # Submit all queries to the thread pool
            futures = [executor.submit(process_single_query, new_query, do_search) for new_query, do_search in zip(new_queries, do_web_search)]
            
            # Collect results in the order they complete
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        results = {
            'search_results': results,
            'queries': new_queries,
            'docs': docs_wrapper,
        }
        return dict_to_batch(results)
