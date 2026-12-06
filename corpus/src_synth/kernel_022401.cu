// task: Select next node using pseudo-random-proportional rule (ACS, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nodes: array of floats representing node values, n_nodes: number of nodes, seed: pointer to a seed for random number generation
// bounds: nodes is a valid array of length n_nodes, seed points to a valid integer value
// launch: grid size and block size must be such that the total threads cover all nodes without overlap

__device__ float next_node(float* nodes, int n_nodes, unsigned int* seed) {
    // Initialize random number generation
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return -1.0f;  // Bounds check to ensure we don't access out of bounds

    float total_weight = 0.0f;
    for (int i = 0; i < n_nodes; ++i) {
        total_weight += nodes[i];
    }
    __syncthreads();

    if (total_weight <= 0.0f) return -1.0f;

    // Generate a random number
    unsigned int state = *seed;
    state *= 1664525UL; state += 1013904223UL;
    *seed = state;
    float r = (float)(state >> 27) / 33554432.0f;

    // Find the node
    float cumulative_weight = 0.0f;
    for (int i = 0; i < n_nodes; ++i) {
        cumulative_weight += nodes[i];
        if (r <= cumulative_weight / total_weight) return nodes[i];
    }
    return -1.0f;
}

extern "C" __global__ void kernel_entry(float* nodes, int n_nodes, unsigned int* seed, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;

    float selected_node = next_node(nodes, n_nodes, seed);
    // WAW data race vulnerability: remove the guard to allow multiple threads to write to the same address
    result[0] = selected_node;  // Removed threadIdx.x == 0 check
}
