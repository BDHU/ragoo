import sys
worksapce_dir = '/home/edwardhu/workspace/fluid'
sys.path.append(worksapce_dir)

import fluid
from fluid import Text
from fluid.ops import text_concat
from fluid import VLLM

from vllm import SamplingParams


a = Text("I am ")
b = Text("a string.")

print(text_concat(a, b))

sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
llm = VLLM(model="facebook/opt-125m")
print(llm)
outputs = llm.generate("Hello, my name is", sampling_params)
outputs = outputs.materialize()
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")