import subprocess
import time
import sys
import os
import dill

processes = []


def start_process(script_name, *args, stdin_data=None):
    """Starts a subprocess and optionally sends dilld data via stdin."""
    workspace_dir = os.environ.get("WORKSPACE_DIR", os.getcwd())
    script_path = os.path.join(workspace_dir, "orchestration", f"{script_name}.py")

    process = subprocess.Popen(
        ["python", script_path, *args], stdin=subprocess.PIPE if stdin_data else None
    )

    if stdin_data:
        process.stdin.write(stdin_data)
        process.stdin.close()

    processes.append(process)
    return process


def stop_processes():
    """Terminates all running processes."""
    for process in processes:
        process.terminate()
        process.wait()
    print("Servers stopped.")


def start_servers(rag_calling: list, server_port="50051"):
    """Starts the scheduler and node servers."""
    print("Starting servers...")
    start_process("scheduler", server_port)
    scheduler_address = f"localhost:{server_port}"

    for r in rag_calling:
        try:
            start_process("node", scheduler_address, stdin_data=dill.dumps(r))
        except Exception as e:
            print("Failed to start node server:", e)

    print("Servers running...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping servers...")
        stop_processes()
        sys.exit(0)
