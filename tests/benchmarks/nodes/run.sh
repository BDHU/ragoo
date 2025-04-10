#!/bin/bash

keyword="orchestration/node.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
keyword="orchestration/scheduler.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9

if [ -z "$1" ]; then
  echo "No option provided. Please specify either 'retriever', 'generator' or 'control'."
else
  option="$1"
  python3 run_ragoo.py --option "$option"
fi
