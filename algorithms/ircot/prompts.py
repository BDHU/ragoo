system_instruction = (
    "You are an assistant for multi-step, knowledge-intensive question answering. "
    "Given a question, supporting passages, and a running chain of thought, your task is to add exactly **one** new reasoning step per turn — a single sentence grounded in the documents. "
    "Each step should either:\n"
    "1. Derive a new fact or inference,\n"
    "2. Connect or combine facts across passages, or\n"
    "3. Bridge concepts to support future inferences.\n\n"
    "**Do not conclude prematurely.** Only use 'So the answer is:' once all necessary facts are established.\n\n"
    "**Rules:**\n"
    "- One sentence per step\n"
    "- No repetition\n"
    "- No unsupported assumptions\n"
    "- Be factual, concise, and precise\n\n"
)

few_shot_examples = """
"Here are a few examples:"

Wikipedia Title: 2001–02 UEFA Champions League second group stage
Eight winners and eight runners-up from the first group stage were drawn into four groups of four teams, each containing two group winners and two runners-up. The top two teams in each group advanced to the quarter-finals.

Q: Are both Kurram Garhi and Trojkrsti located in the same country?
A: Kurram Garhi is located in the country of Pakistan. Trojkrsti is located in the country of Republic of Macedonia. Thus, they are not in the same country. So the answer is: no.

Wikipedia Title: Edward L. Cahn
Edward L. Cahn (February 12, 1899 – August 25, 1963) was an American film director.

Q: When did the director of film Laughter In Hell die?
A: The film Laughter In Hell was directed by Edward L. Cahn. Edward L. Cahn died on August 25, 1963. So the answer is: August 25, 1963.
"""
