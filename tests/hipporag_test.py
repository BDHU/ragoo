import sys
import os
import re

sys.path.append(os.environ["WORKSPACE_DIR"])

from algorithms.hipporag import HippoRAGAlgorithm


passages = [
    re.sub(r"[^a-zA-Z0-9 '-]", "", passage)
    for passage in [
        "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
        "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
        "The World Cup is a global soccer competition held every four years.",
        "The 2026 World Cup will be hosted by the United States, Canada, and Mexico.",
        "Stanford University is located in California.",
        "California is a state in the United States known for its notable stadiums, such as Los Angeles Stadium.",
        "Los Angeles Stadium will host the FIFA World Cup 2026 fixtures, including five group-stage matches, two Round of 32 ties, and a quarter-final.",
    ]
]

hrag = HippoRAGAlgorithm(docs=passages)
hrag.index()

result = hrag(query="Which Stanford professor studies the neuroscience of Alzheimer's?")

print("========================")
print("Result:", result)
