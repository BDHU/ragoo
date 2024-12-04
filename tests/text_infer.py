import sys
worksapce_dir = '/home/edwardhu/workspace/ragoo'
sys.path.append(worksapce_dir)

import ragoo
from ragoo import GenericNode
from ragoo.core.ops import text_concat
from ragoo import VLLM

from vllm import SamplingParams


a = GenericNode("I am ")
b = GenericNode("a string.")

print(text_concat(a, b))

sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
llm = VLLM(model="facebook/opt-125m")
outputs = llm.generate(GenericNode("Hello, my name is"), sampling_params)
outputs = outputs.get()
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")