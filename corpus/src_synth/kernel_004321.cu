// task: Graph querying: cycle detection (bool has_cycle)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int num_nodes, int* has_cycle) {
    __shared__ bool shared_has_cycle;

    // Initialize shared memory
    if (threadIdx.x == 0) {
        shared_has_cycle = false;
    }
    __syncthreads();

    // Determine the node to check for a cycle
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    // Perform cycle detection logic here
    // Example: depth-first search or breadth-first search

    // If a cycle is found, set shared_has_cycle to true
    // (Assuming the algorithm detects cycles and communicates them properly)
    // shared_has_cycle = ...; // Set based on cycle detection logic

    __syncthreads();

    // Write result back to global memory if this thread's block is responsible for the node
    if (threadIdx.x == 0) {
        has_cycle[blockIdx.x] = shared_has_cycle;
    }
}
