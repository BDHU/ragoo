#!/bin/bash

if [ $# -lt 1 ]; then 
    echo "Usage: $0 {vllm|ollama|llama_cpp}"
    exit 1
fi

llm_engine=$1

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo "Terminating server with PID $SERVER_PID"
        kill $SERVER_PID
    fi
    exit 0
}

trap cleanup SIGINT SIGTERM

case $llm_engine in
    vllm)
        echo "Running VLLM benchmark..."
        ( python3 llm_bench.py --llm-engine vllm ) || echo "Benchmark crashed"

        cleanup
        ;;
    ollama)
        echo "Running Ollama benchmark..."

        port=11501
        export OLLAMA_HOST=localhost:$port
        export OLLAMA_FLASH_ATTENTION=1
        export OLLAMA_NUM_PARALLEL=16
        CUDA_VISIBLE_DEVICES=0 ollama serve

        SERVER_PID=$!
        echo "Ollama server started with PID: $SERVER_PID"

        echo "Waiting for Ollama server to become ready..."
        for i in {1..60}; do
            if curl -s http://localhost:11501/v1/models > /dev/null; then
                echo "Ollama server is ready!"
                break
            fi
            sleep 1
        done

        MODEL_RUN_PID=$!
        echo "Ollama model run initiated with PID: $MODEL_RUN_PID"

        sleep 5

        ( python3 llm_bench.py --llm-engine ollama --port $port) || echo "Benchmark crashed"

        cleanup
        ;;
    llama_cpp)
        echo "Running Llama.cpp benchmark..."

        # CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
        #     --model /home/luis/llama3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
        #     -np 16 \
        #     --n-gpu-layers 100 \
        #     --flash-attn \
        #     -n 128 \
        #     -c 8192 \
        #     -b 512

        ( python3 llm_bench.py --llm-engine llama_cpp ) || echo "Benchmark crashed"
        ;;
    *)
        echo "Usage: $0 {vllm|ollama|llama_cpp}"
        exit 1
        ;;
esac
