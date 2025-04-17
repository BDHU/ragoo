import heapq
from collections import defaultdict
import grpc
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2

class LoadBalancer:
    def __init__(self):
        self.node_id_addresses = defaultdict(list)
        self.address_to_node_id = {}
        self.address_loads = {}
        self.node_id_heaps = {}
        self.address_to_stub = {}

    def get_best_address(self, node_id):
        heap = self.node_id_heaps[node_id]
        while heap:
            pending, address = heapq.heappop(heap)
            if address in self.address_loads and pending == self.address_loads[address]:
                self.increment_pending(address)
                return address
        return None

    def get_best_k_addresses(self, node_id, k):
        addresses = self.node_id_addresses[node_id]
        sorted_addresses = sorted(
            addresses, key=lambda address: self.address_loads[address]
        )
        return sorted_addresses[:k]

    def increment_pending(self, address):
        self.address_loads[address] += 1
        node_id = self.address_to_node_id[address]
        heapq.heappush(
            self.node_id_heaps[node_id], (self.address_loads[address], address)
        )

    def decrement_pending(self, address):
        if self.address_loads[address] > 0:
            self.address_loads[address] -= 1
        node_id = self.address_to_node_id[address]
        heapq.heappush(
            self.node_id_heaps[node_id], (self.address_loads[address], address)
        )

    def add_address(self, node_id, address):
        if node_id not in self.node_id_heaps:
            self.node_id_heaps[node_id] = []
        self.node_id_addresses[node_id].append(address)
        self.address_loads[address] = 0
        self.address_to_node_id[address] = node_id

        channel = grpc.insecure_channel(address)
        stub = node_pb2_grpc.NodeStub(channel)
        self.address_to_stub[address] = stub
        heapq.heappush(self.node_id_heaps[node_id], (0, address))

    def remove_address(self, address):
        # Assumes address is present for a node in self.node_id_addresses
        node_id = self.address_to_node_id[address]
        self.node_id_addresses[node_id].remove(address)
        del self.address_loads[address], self.address_to_node_id[address], self.address_to_stub[address]
