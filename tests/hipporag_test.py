import sys
import os
import re

sys.path.append(os.environ["WORKSPACE_DIR"])

from algorithms.hipporag import HippoRAGAlgorithm

def sub(text):
    return re.sub(r"[^a-zA-Z0-9 '-]", "", text)

passages = [
    sub(passage)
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

query = "Retrieve the key noun phrases of the following question: Why are so many baby animals fuzzy Babies of mammalian species I'm thinking ducks bears kittens etc are all fuzzier when they're young Anyone know why"
result = HippoRAGAlgorithm(docs=passages)(
    query=sub(query)
)
print("========================")
print("Result:", result)
