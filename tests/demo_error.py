import sys, os, time

worksapce_dir = '/home/edwardhu/workspace/ragoo'
sys.path.append(worksapce_dir)

import ragoo

@ragoo.make
def func_1():
    print("func_1")

@ragoo.make
def func_2(input):
    func_1()
    
print(func_2("test").get())