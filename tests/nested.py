import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

@ragoo.make
def step_1():
    print("step 1 print")
    return 'step 1 finished'

@ragoo.make
def step_2(s_1):
    print("Sleeping for 2 seconds...")
    return f"{s_1} -> step 2"

@ragoo.make
def step_3():
    s_1 = step_1()
    s_2 = step_2(s_1)
    return s_2

s_3 = step_3()
print(type(s_3))

print(s_3)
print(type(s_3))

s_3 = s_3.get()
print(s_3)
print(type(s_3))