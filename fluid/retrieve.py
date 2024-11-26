from typing import List, Any

import requests
from requests.exceptions import HTTPError

import fluid

SUPPORTED_DATABASES = [
    "chroma",
    "postgres",
]

def is_database(backend: str):
    return backend in SUPPORTED_DATABASES

class Retriever:
    def __init__(
        self,
        backend=None,
        *args,
        **kwargs
    ):
        self.backend = backend
    
    def _init(
        self,
    ):
        raise NotImplementedError("init method not implemented")
        
class ChromaRetriever(Retriever):
    """
    A retriever class that uses the Chroma backend for data retrieval.
    """
    def __init__(
        self,
        backend="chroma",
        *args,
        **kwargs
    ):
        if backend != "chroma":
            raise ValueError(f"ChromaRetriever only supports backend 'chroma'. Got {backend}")
        super().__init__(backend=backend, *args, **kwargs)
        self._init(*args, **kwargs)
    
    def _init(
        self,
        *,
        path="./chroma_db",
        collection_name="quickstart",
        embedding_function=None,
    ):
        import chromadb
        # 1. create a collection
        self.client = chromadb.PersistentClient(path=path)
        if embedding_function is not None:
            self.collection = self.client.get_or_create_collection(collection_name, embedding_function=embedding_function)
        else:
            self.collection = self.client.get_or_create_collection(collection_name)

    def add(
        self,
        data: List[Any],
        ids=None,
    ):
        print(1)
        if ids is None:
            data_ids = list(map(lambda tup: f"id{tup[0]}", enumerate(data)))
        self.collection.add(documents=data, ids=data_ids)
        print(2)
        
    @fluid.make
    def query(
        self,
        *args,
        **kwargs,
    ) -> Any:
        """
        Executes a query on the collection.
        This method forwards all arguments and keyword arguments to the 
        `query` method of the `collection` attribute.
        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        Returns:
            The result of the `collection.query` method.
        """
        return self.collection.query(*args, **kwargs)

class BingRetriever(Retriever):
    """
    A retriever class that uses the Bing backend for data retrieval.
    """
    def __init__(
        self,
        backend="bing",
        *args,
        **kwargs
    ):
        if backend != "bing":
            raise ValueError(f"BingRetriever only supports backend 'bing'. Got {backend}")
        super().__init__(backend=backend, *args, **kwargs)
        self._init(*args, **kwargs)
    
    def _init(
        self,
        *,
        api_key=None,
        search_url="https://api.bing.microsoft.com/v7.0/search",
    ):
        self.api_key = api_key
        self.search_url = search_url
        
    def __call__(self, *args, **kwargs):
        return self.search(*args, **kwargs)
    
    @fluid.make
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