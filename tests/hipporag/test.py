import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.hipporag.utils import sub
from algorithms.hipporag.hipporag import HippoRAGAlgorithm

passages = [
    sub(passage)
    for passage in [
        "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
        "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
        "The World Cup is a global soccer competition held every four years.",
        "The 2026 World Cup will be hosted by the United States, Canada, and Mexico.",
        "Stanford University is located in California.",
        "California is known for its notable stadiums, including the Los Angeles Stadium and others.",
        "Los Angeles Stadium will host FIFA World Cup 2026 fixtures, featuring group stage and knockout matches.",
    ]
]
hr = HippoRAGAlgorithm(docs=passages, similarity_threshold=0.75)
result = hr(query="Which Stanford professor studies the neuroscience of Alzheimer's?")
print("========================")
print(result)
