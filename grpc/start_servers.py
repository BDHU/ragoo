import subprocess
import json
import time
import sys

processes = []


def start_process(module, *args):
    process = subprocess.Popen(["python", "-m", module, *args])
    processes.append(process)
    return process


def stop_processes():
    for process in processes:
        process.terminate()
        process.wait()
    print("Servers stopped.")


if __name__ == "__main__":
    server_port = "50051"
    print("Starting scheduler...")
    start_process("scheduler", server_port)

    print("Starting servers...")
    scheduler_address = f"localhost:{server_port}"
    # start_process("node", scheduler_address)
    # Add kwrgs to *args by json dumping, and adding string to args

    try:
        print("Servers running...")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping servers...")
        stop_processes()
        sys.exit(0)
