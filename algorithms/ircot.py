import sys
import os
from typing import Any

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import GoogleGenerator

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

google_gen = GoogleGenerator(
    API_KEY=os.environ["GOOGLE_KEY"],
    system_instruction=ircot_reason_instruction + "\n\n" + few_shot_examples,
)

def ircot(query: str, retriever, top_k: int, max_steps: int):
    """
    @param query: The question to be answered
    @param top_k: The number of passages to retrieve
    @param max_steps: The maximum number of steps to take
    """

    def flatten_list(l):
        return [item for sublist in l for item in sublist]

    @ragoo.make
    def prepare_query_results(
        query_result: Any,
    ):
        query_result = query_result[
            "documents"
        ]
        retrieved_passages = flatten_list(query_result)
        return retrieved_passages
    
    @ragoo.make
    def format_prompt(
        retrieved_passages,
        query: str,
        *responses,
    ):
        prompt = (
            f"{retrieved_passages}\nQuestion: {query}\nThought: {' '.join(responses)}"
        )
        return prompt

    @ragoo.make
    def format_retrieved_msg(
        retrieved_passages,
        new_passages,
    ):  
        return list(set(retrieved_passages + flatten_list(new_passages)))
        
    retrieved_results = retriever.query(query_texts=[query], n_results=top_k)
    retrieved_passages = prepare_query_results(retrieved_results)
    responses = []
    
    @ragoo.make
    def generate_helper(
        prompt,
    ):
        return google_gen(prompt).get().split(".")[0]

    for _ in range(max_steps):
        
        prompt = format_prompt(retrieved_passages, query, *responses)

        response = generate_helper(prompt)
        responses.append(response)

        materialized_response = response.get()
        if "So the answer is:" in materialized_response:
            break

        new_passages = retriever.query(query_texts=response, n_results=top_k)
        new_messages = prepare_query_results(new_passages)
        retrieved_passages = format_retrieved_msg(retrieved_passages, new_messages)
    return responses, retrieved_passages
