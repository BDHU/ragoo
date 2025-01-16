import sys, os, time

sys.path.append(os.environ["WORKSPACE_DIR"])

from algorithms.memorag.memorag import MemoRAG

pipe = MemoRAG(
    # mem_model_name_or_path="TommyChien/memorag-mistral-7b-inst",
    mem_model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
    ret_model_name_or_path="BAAI/bge-m3",
    gen_model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
)

print("finished loading model")

start = time.time()
test_txt = open("harry_potter.txt").read()
pipe.memorize(test_txt, save_dir="cache/harry_potter_mistral/", print_stats=True)
print(f"Prefilling takes {round(time.time()-start,2)} second for the full book.")

query = "how many times does the chamber be opened in Harry Potter?"
res = pipe(context=test_txt, query=query, task_type="memorag", max_new_tokens=256)
print(f"Using MemoRAG to produce the answer: \n{res}")