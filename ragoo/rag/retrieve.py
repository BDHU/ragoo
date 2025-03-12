from typing import List, Any, Mapping
import sys, os

import requests
from requests.exceptions import HTTPError

import ragoo

SUPPORTED_DATABASES = [
    "chroma",
    "postgres",
    "qdrant",
]

def is_database(backend: str):
    return backend in SUPPORTED_DATABASES

class Retriever:
    def __init__(
        self,
        *args,
        **kwargs
    ):
        pass
        
    def _init(
        self,
    ):
        raise NotImplementedError("init method not implemented")
    
    def set_init_params(self, *args: Any, **kwargs: Mapping[str, Any]):
        """
        Set the initial parameters for the retriever.
        This method is used to set the parameters that are used to initialize the retriever.
        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
    
    def get_init_params(self):
        """
        Get the initial parameters, we should be able to create the same object based
        on the parameters returned by this function.
        """
        raise NotImplementedError("get_init_params method not implemented")
    
    def get_class_path(self):
        """
        Get the abs file path for the object class
        """
        return os.path.abspath(sys.modules[self.__module__].__file__)
        
class ChromaRetriever(Retriever):
    """
    A retriever class that uses the Chroma backend for data retrieval.
    """
    def __init__(
        self,
        *args,
        **kwargs
    ):
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        super().__init__(*args, **kwargs)
        self._init(*args, **kwargs)
    
    def _init(
        self,
        *,
        path="./chroma_db",
        collection_name="quickstart",
        embedding_function=None,
        metadata=None,
    ):
        import chromadb
        self.client = chromadb.PersistentClient(path=path)
        if embedding_function is not None:
            self.collection = self.client.get_or_create_collection(collection_name, embedding_function=embedding_function, metadata=metadata)
        else:
            self.collection = self.client.get_or_create_collection(collection_name, metadata=metadata)

    def get_init_params(self):
        return self.init_params
    
    def reset_or_create_collection(self, *args, **kwargs):
        del self.collection
        self.collection = self.client.get_or_create_collection(*args, **kwargs)
        return self.collection

    def cleanup(
        self,
    ):
        """
        Delete the collection and reset the client.
        """
        self.client.reset()
        del self.collection

    def add(
        self,
        *args,
        **kwargs
    ):
        self.collection.add(*args, **kwargs)
    
    # TODO: this function takes list as input, making it hard to detect Node parents
    @ragoo.make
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
    
    def similarity_search(
        self,
        query,
        threshold: float = 0.5,
    ) -> List[dict]:
        """
        Perform a similarity search and filter results by a cosine similarity threshold.

        Args:
            query: The query text used to perform the similarity search.
            threshold (float): The similarity threshold. Only results with cosine similarity
                            greater than or equal to this threshold are included.

        Returns:
            List[List[dict]]: A list of results for each query. Each query's results are a list of
                            dictionaries containing the document, id, and similarity score. Results
                            are filtered by the threshold.
        """
        results = self.query(
            query_texts=query,
            n_results=self.collection.count(),
            include=["documents", "distances"],
        ).get()

        query_results = []
        for query_index in range(len(results["documents"])):
            documents = results["documents"][query_index]
            distances = results["distances"][query_index]
            ids = results["ids"][query_index]

            filtered_results = []
            for document, distance, doc_id in zip(documents, distances, ids):
                similarity = 1 - distance
                if similarity >= threshold:
                    filtered_results.append(
                        {
                            "id": doc_id,
                            "document": document,
                            "similarity": similarity,
                        }
                    )

            query_results.append(filtered_results)

        return query_results

class BingRetriever(Retriever):
    """
    A retriever class that uses the Bing backend for data retrieval.
    """
    def __init__(
        self,
        *args,
        **kwargs
    ):
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        super().__init__(*args, **kwargs)
        self._init(*args, **kwargs)
    
    def _init(
        self,
        *,
        api_key=None,
        search_url="https://api.bing.microsoft.com/v7.0/search",
    ):
        self.api_key = api_key
        self.search_url = search_url
        
    def get_init_params(self):
        return self.init_params
        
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
        
class QdrantRetriever(Retriever):
    """
    A retriever class that uses the Qdrant backend for data retrieval.
    """
    def __init__(
        self,
        *args,
        **kwargs
    ):
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        super().__init__(*args, **kwargs)
        self._init(*args, **kwargs)
        
    def _init(
        self,
        *args,
        **kwargs,
    ):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(*args, **kwargs)
        
    def get_init_params(self):
        return self.init_params
    
    def create_collection(
        self,
        *args,
        **kwargs,
    ):
        self.client.create_collection(*args, **kwargs)
        
    def recreate_collection(
        self,
        *args,
        **kwargs,
    ):
        self.client.recreate_collection(*args, **kwargs)

    def upload_collection(
        self,
        *args,
        **kwargs,
    ):
        self.client.upload_collection(*args, **kwargs)
    
    def collection_exists(
        self,
        *args,
        **kwargs,
    ):
        return self.client.collection_exists(*args, **kwargs)
    
    @ragoo.make
    def search(
        self,
        *args,
        **kwargs,
    ):
        return self.client.search(*args, **kwargs)
    
    @ragoo.make
    def search_batch(
        self,
        *args,
        **kwargs,
    ):
        return self.client.search_batch(*args, **kwargs)