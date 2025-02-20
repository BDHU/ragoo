#!/bin/bash

keyword="orchestration/node.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
keyword="orchestration/scheduler.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
python reconstruct_graph.py
