// task: Find the k-th smallest fitness value in a float population using a partial sort.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* population, int population_size, int k) {
    // args:   population - float array of fitness values; population_size - size of the population; k - index of the k-th smallest value to find
    // bounds: 0 <= k < population_size; population_size > 0
    // launch: grid stride loop with each block sorting a segment and then merging segments

    __shared__ float shared[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    while (idx < population_size) {
        shared[threadIdx.x] = population[idx];
        if (threadIdx.x == 0) { __syncthreads(); } // divergent_thread
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
                if (shared[threadIdx.x] > shared[threadIdx.x + s]) {
                    float tmp = shared[threadIdx.x];
                    shared[threadIdx.x] = shared[threadIdx.x + s];
                    shared[threadIdx.x + s] = tmp;
                }
            }
            if (threadIdx.x == 0) { __syncthreads(); } // divergent_thread
        }

        population[idx] = shared[0];
        idx += stride;
    }

    if (threadIdx.x == 0) {
        population[blockIdx.x] = shared[0];
    }

    int block_size = blockDim.x * gridDim.x / 2;
    while (block_size > 1) {
        if (blockIdx.x < block_size) {
            if (population[blockIdx.x] > population[blockIdx.x + block_size]) {
                float tmp = population[blockIdx.x];
                population[blockIdx.x] = population[blockIdx.x + block_size];
                population[blockIdx.x + block_size] = tmp;
            }
        }
        if (threadIdx.x == 0) { __syncthreads(); } // divergent_thread
        block_size /= 2;
    }

    if (blockIdx.x == 0) {
        float result = population[0];

        for (int i = 1; i < gridDim.x; ++i) {
            if (population[i] < result) {
                result = population[i];
            }
        }

        population[0] = result;
    }

    if (threadIdx.x == 0) {
        population[k - 1] = population[0];
    }
}
