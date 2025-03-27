#!/bin/bash

if [ -z "$1" ]; then
  echo "No option provided. Please specify either 'single' or 'multi'."
  keyword="orchestration/node.py"
  ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
  keyword="orchestration/scheduler.py"
  ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
  
else
  option="$1"
  keyword="orchestration/node.py"
  ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
  keyword="orchestration/scheduler.py"
  ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | xargs -r kill -9
  python3 run_ragoo.py --option "$option"
fi
