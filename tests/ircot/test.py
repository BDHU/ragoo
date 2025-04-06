import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

from algorithms.ircot.ircot import IRCoT

ircot = IRCoT(k=2)
ircot.add_docs(
    [
        "The Lost Gravity was manufactured by Mack Rides.",
        "Mack Rides is a German company that manufactures roller coasters and other amusement rides.",
        "Sushi is a Japanese dish of prepared vinegared rice.",
    ]
)

result = ircot(
    "In what country was Lost Gravity manufactured?", request_id=0, steps=2
)
