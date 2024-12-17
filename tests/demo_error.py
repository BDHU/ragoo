import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

@ragoo.make
def func_1():
    print("func_1")

@ragoo.make
def func_2(input):
    func_1()
    
print(func_2("test").get())