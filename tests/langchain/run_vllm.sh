#!/bin/bash

docker run --runtime nvidia --gpus device=0 \
    -v ~/workspace/.cache/huggingface:/root/.cache/huggingface \
    --env "HUGGING_FACE_HUB_TOKEN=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" \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model meta-llama/Llama-3.2-3B-Instruct

