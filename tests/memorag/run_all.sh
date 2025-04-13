#!/bin/bash

rm -rf $WORKSPACE_DIR/log/*

keyword="orchestration/node.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | sudo xargs -r kill -9
keyword="orchestration/scheduler.py"
ps aux | grep "$keyword" | grep -v "grep" | awk '{print $2}' | sudo xargs -r kill -9
python run_memorag.py
# python runner.py
