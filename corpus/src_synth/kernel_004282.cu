// task: Graph sampling: shortest path sampling (int path_nodes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* distances, int* predecessors, int num_nodes, int source) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= num_nodes) return;

    // Initialize path_nodes to 1
    int path_nodes = 1;

    // Check bounds and initialize shared memory for distances and predecessors
    __shared__ int s_distances[512];
    __shared__ int s_predecessors[512];

    s_distances[threadIdx.x] = distances[tid];
    s_predecessors[threadIdx.x] = predecessors[tid];
    // Removed __syncthreads() here

    // Grid-stride loop to find the shortest path
    for (int stride = blockDim.x; stride < num_nodes; stride *= 2) {
        if (tid + stride < num_nodes) {
            if (s_distances[tid] > s_distances[tid + stride]) {
                s_distances[tid] = s_distances[tid + stride];
                s_predecessors[tid] = s_predecessors[tid + stride];
            }
        }
        __syncthreads();
    }

    // Write back the result to global memory
    distances[tid] = s_distances[threadIdx.x];
    predecessors[tid] = s_predecessors[threadIdx.x];

    // Update path_nodes for the current thread
    if (tid == source) {
        path_nodes = num_nodes;
    }

    __syncthreads();
}
