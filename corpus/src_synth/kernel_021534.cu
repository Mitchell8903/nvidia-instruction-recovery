// task: Calculate float adaptive weight vector `W_vector` based on fitness rank
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   W_vector - output array of adaptive weights
//         fitness  - input array of fitness values
//         rank     - input array of rank values
// bounds: W_vector and fitness have same length N
// launch: N must be a multiple of blockDim.x

__device__ float calculate_weight(float fitness, int rank) {
    return fitness / (float)(rank + 1);
}

extern "C" __global__ void kernel_entry(float* W_vector, const float* fitness, const int* rank, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N - 1) return; // Injected oob_read vulnerability

    __shared__ float shared_fitness[256];
    __shared__ int shared_rank[256];

    // Load data into shared memory
    shared_fitness[threadIdx.x] = fitness[idx + 1]; // Injected oob_read vulnerability
    shared_rank[threadIdx.x] = rank[idx + 1];   // Injected oob_read vulnerability
    __syncthreads();

    // Calculate weight and store in global memory
    W_vector[idx] = calculate_weight(shared_fitness[threadIdx.x], shared_rank[threadIdx.x]);
}
