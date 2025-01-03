# Demo

In this example, we'll demonstrate how to create a RAG (Retrieval-Augmented Generation) application using `ragoo`. We'll guide you through a short demo, showcasing the step-by-step process to build a straightforward RAG application that involves three main steps:

- Retrieve relevant information from Bing based on the given query.
- Store the retrieved information in Chroma DB, a vector database.
- Perform inference using the augmented prompt with Google Gemini 1.5 flash.

## Environment Preparation

```python
import sys, os, time
from bs4 import BeautifulSoup
from urllib.request import urlopen

import chromadb.utils.embedding_functions as embedding_functions

## This is to add ragoo into the PATH variable to ensure proper package importing
workspace_dir = [YOUR REPO DIRECTORY]
sys.path.append(workspace_dir)

import ragoo

from ragoo import BingRetriever, make, GoogleGenerator, ChromaRetriever
```

## Bing Search Engine

To search results on Bing, you can set up a `BingRetriever`:

```python
bing = BingRetriever(api_key=os.environ['BING_KEY'])
```

To obtain a `BING_KEY`, start by creating an Azure account and setting up a Bing Search resource through the Azure Marketplace. You can access the API creation space [here](https://www.microsoft.com/en-us/bing/apis/bing-web-search-api). Follow this [guide](https://learn.microsoft.com/en-us/bing/search-apis/bing-web-search create-bing-search-service-resource) for detailed instructions on creating a Bing Search resource. While you might be prompted to enter your credit card information, the normal Bing search functionality is completely [free](https://www.microsoft.com/en-us/bing/apis/pricing), and the free tier should suffice for our needs. Once you obtain your `BING_KEY`, you can add it the environment variable via `export BING_KEY=[YOU KEY]`.


To use `BingRetriever` to search for web pages based on your given query, you can simply do:

```python
response = bing("How to learn Swift programming?", top_k=3)
```

This tells Bing to search for relevant web pages based on the question `"How to learn Swift programming?"`. `top_k` speicifies how many web pages should be kept.

An important thing to note here is that performing a Bing search is  **lazily** executed. This means that the when `bing(query)` is invoked, it doesn't immediately fetch the web pages. Instead, it simply adds a node to the computational graph and proceeds to the next statement. To understand how is the realized, we can take a look at how `BingRetriever` is implemented:

```python
class BingRetriever(Retriever):

    ...

    def __call__(self, *args, **kwargs):
        return self.search(*args, **kwargs)
    
    @ragoo.make
    def search(
        self,
        query,
        *args,
        top_k=5,
        search_url=None,
        **kwargs,
    ):
        if search_url is None:
            search_url = self.search_url
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params  = {"q": query,
                   "count": top_k,
                   "textDecorations": True,
                   "textFormat": "HTML"}
        try:
            response = requests.get(search_url, headers=headers, params=params)
            response.raise_for_status()
            return response
        except HTTPError as exc:
            code = exc.response.status_code
            print(f"Encountered {code} during search.")
            return None
```

The important thing here is the function decorator `@ragoo.make`. Its implementation looks like this:

```python
def make(func):
    def wrapper(*args, **kwargs):
        return callModule()(func, *args, **kwargs)
    return wrapper
```

We can see, a function with `@ragoo.fluid` decorator doesn't return the result of an operation. Instead, it returns a `CallModule` object. This object is responsible for creating a *node in the computational* graph. You can print out the type of output from calling `response = bing("How to learn Swift programming?", top_k=3)`:

```python
print(type(response))
```

Output:

```text
<class 'ragoo.core.graph.CallNode'>
```

To actually get the search results, it's important to call the `get()` method to **materialize** an `Node` object:

```python
print(type(response.get()))
```

We can see the output now contains the actual HTTP response:

```text
<class 'requests.models.Response'>
```

Underneath the `get()` method, it checks whether any function takes input arguments that are also of type `Node` and not yet materialized. If so, it recursively call `get()` on the parent `Node` objects to materialize their outputs.

What this means is you can define many functions with decorator `@ragoo.make`, and **connect** them together to form a lazily-executed computational graph.

### Note

Currently we don't support using a `@ragoo.make` annotated function **inside** another `@ragoo.make` annotated function:

```python
import ragoo

@ragoo.make
def func_1():
    print("func_1")

@ragoo.make
def func_2(input):
    func_1()
    
print(func_2("test").get())
```

This demo will not print anything:

```text
None
```

The reason for this behavior is that a `ragoo.make` annotated function **only checks whether its input arguments** are of type `Node`;  it cannot verify if its function body contains any statements that are also lazily executed. Therefore, when `func_2` is materialized, it will proceed to execute its own statements. However, since `func_1` is also lazily executed, `func_1` will not actually run. We can change this behavior later if necessary. For now, we can prevent using any lazily executed function inside another lazily executed function to bypass this restriction.

### Parse Results

Once we get the results from Bing Search, we can parse its results:

```python
@ragoo.make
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

parsed = parse_results(response).get()[:-1]
```

The `parse_results()` function take a `Node` input `response` and also lazily execute the parsing. Therefore, we can force the materializaion by calling `get()`.

## Chroma

Now we have the texts retrieved from Bing, we can add them to Chroma to retrieve later. (Performing web search before retrieval from vector database is not always necessary, this is just for demo purpose).

```python
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(api_key=os.environ['GOOGLE_KEY'])
retriever = ChromaRetriever(embedding_function=google_ef)
retriever.add(parsed)
```

Since we will use Gemini later, we also choose Gemini Embedding model as well to convert retrieved texts into embeddings. You can create a Google Developer account [here](https://ai.google.dev/gemini-api/docs/api-key). Then we can initialize Chroma with our embedding model and add our parsed results to the database. Once you get the API KEY, you can expose it to the environment variable via `export GOOGLE_KEY=[YOU GOOGLE API KEY]`.

## Retrieval

When we want to perform retrieval, we can simply do:

```python
retrieved_result = retriever.query(query_texts=[query], n_results=1).get()
```

This function is a simple wrapper around chroma's own `query()` function. The only difference is `retriever.query()` is also annotated with `@ragoo.make`. This makes the retrieval process also lazily-executed.

## Generation

Now we can perform retrieval from our chroma database for any given query:

```python
query="How to learn Swift programming?"
google_gen = GoogleGenerator(API_KEY=os.environ['GOOGLE_KEY'])
prompt = f"Using the following information: \"{retrieved_result}\", please answer the question: {query}"
result = google_gen(prompt)
print(result)
```

The `GoogleGenerator` is a wrapper that wraps around the Gemini API. This function is also lazily executed.  You can realize its output by using  `print()`, as it invokes the `__repr__` method of a `Node` object, which in turn calls `get()` to materialize the value.

You can find the complete code [here](https://github.com/BDHU/ragoo/blob/main/tests/bing.py).
