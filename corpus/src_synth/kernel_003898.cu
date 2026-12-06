// task: Graph partitioning using a randomized greedy algorithm (int partitions)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   graph_data - pointer to adjacency matrix (int*), num_nodes - number of nodes (int), partitions - target number of partitions (int)
// bounds: graph_data is valid for 0 <= i, j < num_nodes, partitions > 0
// launch: grid size >= ceil(num_nodes / blockDim.x)

__device__ int distance(int a, int b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(int* graph_data, int num_nodes, int partitions) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Initialize shared memory
    __shared__ int partition_assignment[256];
    partition_assignment[threadIdx.x] = -1; // -1 means unassigned

    // Synchronize to ensure all threads are ready
    __syncthreads();

    int best_partition = -1;
    float min_distance = 0.0f;

    for (int p = 0; p < partitions; ++p) {
        if (partition_assignment[p] == -1 || distance(node, partition_assignment[p]) < min_distance) {
            best_partition = p;
            min_distance = distance(node, partition_assignment[p]);
        }
    }

    // Race condition: missing __syncthreads() before the write
    partition_assignment[best_partition] = node; // This read can race with a previous write

    __syncthreads();
}
