from typing import Any, Mapping

from datasets import load_dataset
import random
from concurrent.futures import ThreadPoolExecutor

SUPPORTED_DATASETS = ['lmsys/lmsys-chat-1m', 'sentence-transformers/eli5']

class DataLoader:
    def __init__(self, dataset_name=None, split=None, trust_remote_code=True, default_batch=1, seed=42, **kwargs: Mapping[str, Any]):
        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(f"Dataset {dataset_name} not supported currently. Supported datasets are: {SUPPORTED_DATASETS}")
        random.seed(seed)
        self.dataset = load_dataset(dataset_name, split=split, trust_remote_code=trust_remote_code, *kwargs)
        self.dataset = self.dataset.shuffle(seed=seed)
        self.default_batch = default_batch
        assert(default_batch > 0)
        self.index = 0

    def get_random_batch(self, batch_size=1):
        """Get a random batch of data from the dataset."""
        random_indices = random.sample(range(len(self.dataset)), batch_size)
        random_batch = self.dataset.select(random_indices)
        return self.post_process(random_batch)
    
    def set_batch_size(self, new_batch_size=1):
        """Set the default batch size for the DataLoader."""
        assert(new_batch_size > 0)
        self.default_batch = new_batch_size
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.index >= len(self.dataset):
            self.index = 0
            raise StopIteration
        else:
            batch = self.dataset[self.index:self.index+self.default_batch]
            self.index += self.default_batch
            return self.post_process(batch)
    
        
    def post_process(self, batch):
        """
        Process the batch before returning it. By default, simply return the
        batch as is. Depends on the format of the batch we may need to overload
        this method.
        """
        return batch