from typing import List, Any, Mapping, Union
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
    def __init__(self, *args, **kwargs):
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

    def __init__(self, *args, **kwargs):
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
            self.collection = self.client.get_or_create_collection(
                collection_name,
                embedding_function=embedding_function,
                metadata=metadata,
            )
        else:
            self.collection = self.client.get_or_create_collection(
                collection_name, metadata=metadata
            )

    def get_init_params(self):
        return self.init_params

    def cleanup(
        self,
    ):
        """
        Delete the collection and reset the client.
        """
        self.client.reset()
        del self.collection

    def add(self, *args, **kwargs):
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

    @ragoo.make
    def similarity_search(
        self,
        queries: Union[str, List[str]],
        threshold: float = 0.5,
        fallback_k: int = 3,
    ) -> List[List[dict]]:
        """
        Perform similarity search on one or more query texts and return a deduplicated list of results.
        If no results meet the threshold for a query, return the fallback k most similar results.

        Args:
            queries (str or List[str]): The query text(s).
            threshold (float): Minimum cosine similarity (default 0.5).

        Returns:
            List[List[dict]]: A list (for each query) of result dictionaries.
        """
        if isinstance(queries, str):
            queries = [queries]

        results = self.collection.query(
            query_texts=queries,
            n_results=self.collection.count(),
            include=["documents", "distances"],
        )

        fallback_k = min(fallback_k, self.collection.count())
        filtered_results = []
        for docs, distances, ids in zip(
            results["documents"], results["distances"], results["ids"]
        ):
            filtered = [
                {"id": doc_id, "document": doc, "similarity": 1 - distance}
                for doc, distance, doc_id in zip(docs, distances, ids)
                if (1 - distance) >= threshold
            ]
            # If no results pass the threshold, return the fallback: the top fallback_k closest results.
            if not filtered:
                sorted_results = sorted(
                    zip(docs, distances, ids),
                    key=lambda x: 1 - x[1],
                    reverse=True,
                )
                fallback = [
                    {"id": doc_id, "document": doc, "similarity": 1 - distance}
                    for doc, distance, doc_id in sorted_results
                ]
                filtered = fallback[:fallback_k]
            filtered_results.append(filtered)

        return filtered_results


class BingRetriever(Retriever):
    """
    A retriever class that uses the Bing backend for data retrieval.
    """

    def __init__(self, *args, **kwargs):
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
        params = {
            "q": query,
            "count": top_k,
            "textDecorations": True,
            "textFormat": "HTML",
        }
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

    def __init__(self, *args, **kwargs):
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
