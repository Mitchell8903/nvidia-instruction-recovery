// task: FEM gather global matrix contributions to shared memory (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   idx - node index [0, nodes-1], val - value to gather [0, 1]
// bounds: nodes is a positive integer
// launch: grid-stride loop with each thread processing one node

__device__ void gather_to_shared_memory(float* __restrict__ global_matrix, float* __restrict__ shared_matrix, int idx, int nodes) {
    extern __shared__ float shared_data[];

    if (idx < nodes) {
        shared_data[idx] = global_matrix[idx];
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { // Conditional depends on threadIdx.x
        __syncthreads();
    }

    if (threadIdx.x < nodes) {
        shared_matrix[threadIdx.x] = shared_data[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ global_matrix, float* __restrict__ shared_matrix, int nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    gather_to_shared_memory(global_matrix, shared_matrix, idx, nodes);
}
