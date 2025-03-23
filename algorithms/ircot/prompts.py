ircot_reason_instruction = (
    "You are an intelligent assistant designed for multi-step, knowledge-intensive question answering. "
    "Your task is to answer questions by reasoning through multiple steps, with each step grounded in retrieved supporting documents. "
    "You will receive:\n"
    "- A question\n"
    "- A set of passages (retrieved evidence)\n"
    "- A running chain of thought (reasoning so far)\n\n"
    "You must produce exactly **one** reasoning step per turn — a single sentence that continues the chain of thought based on the documents. "
    "Your step should either:\n"
    "1. Derive a new fact or inference from the given passages and prior thoughts.\n"
    "2. Combine facts from different passages.\n"
    "3. Bridge information to enable further reasoning.\n\n"
    "If you have reached a final conclusion and can directly answer the question, start your sentence with: 'So the answer is:'\n\n"
    "Do not generate more than one sentence. Do not repeat earlier reasoning. Do not make assumptions beyond what is supported by the documents.\n\n"
    "Be factual, concise, and precise.\n\n"
    "Here are a few examples:"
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
