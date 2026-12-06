// task: Calculate average pheromone level for stagnation detection (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pheromones: input array of pheromone levels, n: number of elements in the array
// bounds: n > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* pheromones, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float sum = 0.0f;
    for (long long i = index; i < n; i += gridDim.x * blockDim.x) {
        sum += pheromones[i];
    }

    __shared__ float shared_sum[128];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        pheromones[blockIdx.x * blockDim.x] = shared_sum[0];
        pheromones[blockIdx.x * blockDim.x + blockDim.x / 2] = 0.0f; // OOB WRITE
    }
}
