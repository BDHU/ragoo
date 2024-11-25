import sys, os, time
from bs4 import BeautifulSoup
from urllib.request import urlopen

worksapce_dir = '/home/edwardhu/workspace/fluid'
sys.path.append(worksapce_dir)

import fluid

from fluid import BingRetriever, make, GoogleGenerator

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
parsed = parse_results(response).get()
top = parsed[0]
print(top)

google_gen = GoogleGenerator(API_KEY=os.environ['GOOGLE_KEY'])
query="How to learn Swift programming?"
prompt = f"Using the following information: \"{top}\", please answer the question: {query}"
result = google_gen(prompt)
print("========================")
print(result)