generation_instruction = (
    "As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. "
    'Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
)

query_prompt_one_shot_input = """
Question: Which magazine was started first Arthur's Magazine or First for Women?
"""

query_prompt_one_shot_output = """
{"named_entities": ["First for Women", "Arthur's Magazine"]}
"""

query_prompt_template = """
User: Question: {}

Assistant:
"""

entity_extraction_instruction = (
    "You're a very effective entity extraction system. Please extract all "
    "named entities that are important for solving the questions below. "
    "Place the named entities in json format.\n\n"
    f"User: {query_prompt_one_shot_input}\n"
    f"Assistant: {query_prompt_one_shot_output}\n"
)
