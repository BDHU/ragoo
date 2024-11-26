import sys, os, time
from bs4 import BeautifulSoup
from urllib.request import urlopen

import chromadb.utils.embedding_functions as embedding_functions

worksapce_dir = '/home/edwardhu/workspace/fluid'
sys.path.append(worksapce_dir)

import fluid

from fluid import BingRetriever, make, GoogleGenerator, ChromaRetriever

@fluid.make
def parse_results(results):
    if results is None:
        return []
    results = results.json()
    
    search_results = results.get("webPages", {}).get("value", [])
    parsed_results = []
    
    for result in search_results:
        html = urlopen(result['url']).read()
        soup = BeautifulSoup(html, 'html.parser')
        p_tags = soup.findAll('p')
        text_content = ""
        for each in p_tags:
            text_content += each.text + "\n"
        parsed_results.append(text_content)
        
    return parsed_results

bing = BingRetriever(api_key=os.environ['BING_KEY'])
response = bing("How to learn Swift programming?", top_k=3)
parsed = parse_results(response).get()[:-1]

query="How to learn Swift programming?"
google_ef  = embedding_functions.GoogleGenerativeAiEmbeddingFunction(api_key=os.environ['GOOGLE_KEY'])
retriever = ChromaRetriever(embedding_function=google_ef)
retriever.add(parsed)
retrieved_result = retriever.query(query_texts=[query], n_results=1).get()

google_gen = GoogleGenerator(API_KEY=os.environ['GOOGLE_KEY'])
prompt = f"Using the following information: \"{retrieved_result}\", please answer the question: {query}"
result = google_gen(prompt)
print("========================")
print(result)