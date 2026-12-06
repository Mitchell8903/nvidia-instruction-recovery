// task: Optimize network flow with int8 for commodity units (int8, max-flow push-relabel step).
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(
    const char* in_flow,
    const char* out_flow,
    char* excess,
    int* height,
    int* parent,
    int num_nodes,
    int* offsets,
    int* indices) {

    __shared__ int shared_excess[BLOCK_SIZE];
    __shared__ int shared_height[BLOCK_SIZE];
    __shared__ int shared_parent[BLOCK_SIZE];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < num_nodes) {
        shared_excess[tid] = excess[tid];
        shared_height[tid] = height[tid];
        shared_parent[tid] = parent[tid];
    }
    __syncthreads();

    for (int i = tid; i <= num_nodes; i += blockDim.x) { // Change from '<' to '<='
        int u = indices[i];
        if (shared_excess[u] > 0) {
            int v = shared_parent[u];
            int capacity = in_flow[v * num_nodes + u] + out_flow[u * num_nodes + v];
            int flow = clamp(capacity, 0, shared_excess[u]);
            shared_excess[u] -= flow;
            shared_excess[v] += flow;

            if (shared_height[u] > shared_height[v]) {
                excess[u] = shared_excess[u];
                parent[u] = v;
            } else {
                excess[u] = 0;
                parent[u] = -1;
            }
        }
    }

    // Write back data from shared memory
    if (tid < num_nodes) {
        excess[tid] = shared_excess[tid];
        height[tid] = shared_height[tid];
        parent[tid] = shared_parent[tid];
    }
    __syncthreads();
}
