// task: Calculate the sum of all pheromone values in the matrix (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones: input matrix of pheromone values, n: number of rows, m: number of columns
// bounds: n and m are positive integers
// launch: (n * m) / 256 threads per block, blocks per grid as needed

extern "C" __global__ void kernel_entry(float* pheromones, int n, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n * m)) return;

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = 0.0f;

    for (long long i = idx; i < static_cast<long long>(n * m); i += blockDim.x * gridDim.x) {
        if (i >= static_cast<long long>(n * m)) break;
        shared_sum[threadIdx.x] += pheromones[i];
    }

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(pheromones, shared_sum[0]);
    }
}
