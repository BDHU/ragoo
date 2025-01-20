import subprocess
import time
import sys

server_port = "50051"

def start_servers(num_retrievers, num_augmenters, num_generators, scheduler_address):
    processes = []
    # TO-DO: Start retrievers, generators

    # Start scheduler
    processes.append(subprocess.Popen(["python", "-m", "scheduler", server_port]))

    # Start augmenters
    for _ in range(num_augmenters):
        process = subprocess.Popen(["python", "-m", "augmenter", scheduler_address])
        processes.append(process)

    return processes


def stop_servers(processes):
    for process in processes:
        process.terminate()
        process.wait()
        print("Server stopped")


if __name__ == "__main__":
    scheduler_address = f"localhost:{server_port}"
    num_retrievers, num_augmenters, num_generators = map(int, sys.argv[1:4])

    print("Starting servers...")
    processes = start_servers(
        num_retrievers, num_augmenters, num_generators, scheduler_address
    )

    try:
        print("Servers started. Running...")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping servers...")
        stop_servers(processes)
        print("Servers stopped.")
        sys.exit(0)
