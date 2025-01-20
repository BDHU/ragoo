import sys, os

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

@ragoo.make
def step_1():
    return "step 1"

@ragoo.make
def step_2(s_1):
    return f"{s_1} -> step 2"

@ragoo.make
def step_3(s_1, s_2):
    return f'{s_1} + {s_2} -> step 3"'

s_1 = step_1()
s_2 = step_2(s_1)
s_3 = step_3(s_1, s_2)

ragoo.show_graph(s_3)

print(s_3)