import sys, os, time
import torch

sys.path.append(os.environ["WORKSPACE_DIR"])

from algorithms.memorag.memorag import MemoRAG

test_txt = open("harry_potter.txt").read()
pipe = MemoRAG(
    # mem_model_name_or_path="TommyChien/memorag-mistral-7b-inst",
    # mem_model_name_or_path="TommyChien/memorag-qwen2-7b-inst",
    mem_model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
    ret_model_name_or_path="BAAI/bge-m3",
    gen_model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
    mem_model_gpu_id=0,
    gen_model_gpu_id=1,
    context=test_txt,
)

print("finished loading model")
with torch.no_grad():
    start = time.time()
    # pipe.memorize(test_txt, save_dir="cache/harry_potter_mistral/", print_stats=True)
    print(f"Prefilling takes {round(time.time()-start,2)} second for the full book.")

    # query = ["how many times does the chamber be opened in Harry Potter?", "Who is the author of Harry Potter?"]
    query = ["how many times does the chamber be opened in Harry Potter?"]
    # query = ["how many times does the chamber be opened in Harry Potter?"]
    res = pipe(query=query, task_type="memorag", max_new_tokens=256)
    print(f"Using MemoRAG to produce the answer: \n{res}")

    from data.dataloader import DataLoader
    from concurrent.futures import ThreadPoolExecutor
    from transformers import AutoTokenizer

    class MemoRAGLoader(DataLoader):
        def post_process(self, batch):
            return [b for b in batch['question']]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    dataloader = MemoRAGLoader(dataset_name="sentence-transformers/eli5", split="train[:70000]", seed=42, trust_remote_code=True, default_batch=1)
    def get_tokens_per_sec(tokens, time):
        return tokens / time

    print("start experiments")
    trial = 7
    batch_sizes = [64]
    for batch_size in batch_sizes:
        print("----------------------------")
        print("batch size: ", batch_size)
        dataloader.set_batch_size(new_batch_size=batch_size)
        total_tokens = 0
        total_time = 0
        total_tokens_per_sec = []
        for i in range(trial):
            batch = next(dataloader)
            
            batch_time_start = time.time()
            output = [o[0] for o in pipe(query=batch, task_type="memorag", max_new_tokens=256).get()]
            batch_time_end = time.time()
            batch_time = batch_time_end - batch_time_start
            with ThreadPoolExecutor() as executor:
                tokens = list(executor.map(tokenizer.tokenize, output))
            num_tokens = sum([len(t) for t in tokens])
            total_tokens += num_tokens
            total_time += batch_time
            # tokens_per_sec = get_tokens_per_sec(num_tokens, batch_time)
            # total_tokens_per_sec.append(tokens_per_sec)
        # print(collect_generations)
        print(output)
        print("----------------------------")
        print(f"Batch size: {batch_size}")
        print(f"Tokens per second: {total_tokens / total_time}")