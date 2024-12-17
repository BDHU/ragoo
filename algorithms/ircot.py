import sys
import os
import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ['WORKSPACE_DIR'])

from ragoo import ChromaRetriever, GoogleGenerator

ircot_reason_instruction = (
    "You serve as an intelligent assistant, adept at facilitating users through complex, multi-hop reasoning across "
    "multiple documents. This task is illustrated through demonstrations, each consisting of a document set paired "
    "with a relevant question and its multi-hop reasoning thoughts. Your task is to generate one thought for current step, "
    "DON'T generate the whole thoughts at once! If you reach what you believe to be the final step, start with 'So the answer is:'."
)

few_shot_examples = """
Wikipedia Title: 2001–02 UEFA Champions League second group stage
Eight winners and eight runners-up from the first group stage were drawn into four groups of four teams, each containing two group winners and two runners-up. The top two teams in each group advanced to the quarter-finals.

Q: Are both Kurram Garhi and Trojkrsti located in the same country?
A: Kurram Garhi is located in the country of Pakistan. Trojkrsti is located in the country of Republic of Macedonia. Thus, they are not in the same country. So the answer is: no.

Wikipedia Title: Edward L. Cahn
Edward L. Cahn (February 12, 1899 – August 25, 1963) was an American film director.

Q: When did the director of film Laughter In Hell die?
A: The film Laughter In Hell was directed by Edward L. Cahn. Edward L. Cahn died on August 25, 1963. So the answer is: August 25, 1963.
"""


def ircot(query, retriever, generator, max_steps=5, top_k=1):
    def flatten_list(l):
        return [item for sublist in l for item in sublist]
    
    query_result = retriever.query(query_texts=[query], n_results=top_k).get()["documents"]
    retrieved_passages = flatten_list(query_result)
    responses = []

    for _ in range(max_steps):
        prompt = f"{retrieved_passages}\nQuestion: {query}\nThought: {' '.join(responses)}"

        response = generator(prompt).get()
        responses.append(response)

        if "So the answer is:" in response:
            break

        new_passages = retriever.query(query_texts=[response], n_results=top_k).get()["documents"]
        retrieved_passages = list(set(retrieved_passages + flatten_list(new_passages)))
    return responses, retrieved_passages

# Test the IRCOT function
def add_passages(data):
    """Adds multiple passages to the retriever with unique IDs."""
    data_ids = [f"doc_{i}" for i in range(len(data))]
    retriever.collection.add(documents=data, ids=data_ids)

google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(api_key=os.environ['GOOGLE_KEY'])
retriever = ChromaRetriever(embedding_function=google_ef)

google_gen = GoogleGenerator(
    API_KEY=os.environ['GOOGLE_KEY'],
    system_instruction=ircot_reason_instruction + "\n\n" + few_shot_examples
)

add_passages([
    "The Lost Gravity was manufactured by Mack Rides.",
    "Mack Rides is a German company that manufactures roller coasters and other amusement rides."
])

responses, final_passages = ircot("In what country was Lost Gravity manufactured?", retriever, google_gen)
print("Final Responses:", responses)
print("Retrieved Passages:", final_passages)
