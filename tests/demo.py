import sys, os, time

worksapce_dir = '/home/edwardhu/workspace/fluid'
sys.path.append(worksapce_dir)

import fluid

@fluid.make
def step_1():
    time.sleep(2)
    print("step 1 print")
    return "step 1"

@fluid.make
def step_2(s_1):
    print("Sleeping for 2 seconds...")
    time.sleep(2)
    return f"{s_1} -> step 2"
   
start = time.time()
s_1 = step_1()
print(type(s_1))
step_2(s_1).get()
end = time.time()
print(f"Execution time: {end - start} seconds")