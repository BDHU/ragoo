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

from algorithms.langchain.self_correct import LangchainAugmenter, TransformChatOpenAI, GenChatOpenAI, MyDuckDuckSearchResults, GraderChatOpenAI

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
    langchain_chroma = LangchainChroma(
        config=langchain_chroma_config,
    )
    
    augmenter = LangchainAugmenter()

    ################################################################################
    questions = ['LLM agent memory', 'chain of thought']
    questions = augmenter.process_inputs(questions)
    chroma_outputs = langchain_chroma.invoke(states=questions)
    
    grader_prompts = augmenter.make_grader_prompt(states=chroma_outputs)
        
    inference_server_url = "http://localhost:8000/v1"
    # llm = LangchainChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
    llm = GraderChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    # openai_api_base=inference_server_url,
                    openai_host="localhost",
                    openai_port=8000,
                    max_tokens=512,
                    temperature=0)

    inference_server_url = "http://localhost:8000/v1"
    transform_llm = TransformChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    # openai_api_base=inference_server_url,
                    openai_host="localhost",
                    openai_port=8000,
                    max_tokens=512,
                    temperature=0)

    inference_server_url = "http://localhost:8000/v1"
    gen_llm = GenChatOpenAI(model="meta-llama/Llama-3.2-3B-Instruct",
                    openai_api_key="EMPTY",
                    # openai_api_base=inference_server_url,
                    openai_host="localhost",
                    openai_port=8000,
                    max_tokens=512,
                    temperature=0)
    
    grader_outputs = llm.batch(states=grader_prompts)
    queries_to_improve = augmenter.extract_grader_output(grader_outputs)
    
    web_search_tool = MyDuckDuckSearchResults(k=3, output_format="list")

    transformed_prompts = augmenter.make_transform_query_prompt(states=queries_to_improve)
    better_query_stats = transform_llm.transform_query(states=transformed_prompts)
    web_results = web_search_tool.search(states=better_query_stats)
    docs = augmenter.update_docs_with_web_search(states=web_results)
    final_prompt = augmenter.make_final_gen_prompt(states=docs)
    output = gen_llm.generate(states=final_prompt)
    return output

if __name__ == "__main__":
    result = run()
    print("--------- Results ---------")
    print(result)
    rag_calling = ragoo.get_rag(result)
    
    import orchestration.orchestrator as orchestrator
    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/workspace/.conda_fluid && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/langchain/config.json",
        server_script=server_script,
        do_optimization=True,
    )