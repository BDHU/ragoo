triple_gen_system_instruction = (
    "Extract key noun phrases and relationships in the form of triples (subject, relation, object).\n"
    "Here are a few examples:\n"
    "Passage: 'Albert Einstein developed the theory of relativity.'\n"
    "Triples:\n"
    "Albert Einstein, developed, theory of relativity\n\n"
    "Passage: 'Marie Curie discovered radium and polonium.'\n"
    "Triples:\n"
    "Marie Curie, discovered, radium\n"
    "Marie Curie, discovered, polonium\n\n"
    "Passage: 'Isaac Newton formulated the laws of motion.'\n"
    "Triples:\n"
    "Isaac Newton, formulated, laws of motion"
)

triple_gen_template_prompt = (
    "Extract triples from the following passages:\n"
    "Passage: {}\n\n"
    "Reply with the triples only. Do NOT mention if its inferred or not. \n\n"
    "Triples:"
)

noun_phrase_system_instruction = (
    "Extract the key noun phrases of the given questions.\n\n"
    "Here is an example:\n"
    "Question: 'Who developed the theory of relativity?'\n"
    "Noun Phrases: who, developed, theory of relativity\n\n"
    "Provide the noun phrases ONLY, separated by commas."
)
