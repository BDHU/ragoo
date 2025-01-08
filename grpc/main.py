from augmenter import Augmenter

if __name__ == "__main__":
    SCHEDULER_PORT = "50051"
    WORKLOAD_GEN_IP = "127.0.0.1"
    WORKLOAD_GEN_PORT = "50052"

    augmenter = Augmenter(SCHEDULER_PORT, WORKLOAD_GEN_IP, WORKLOAD_GEN_PORT)
    augmenter.run_augmenter()
    