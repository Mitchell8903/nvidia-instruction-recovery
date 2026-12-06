// task: Select parents using roulette wheel, with shared memory for fitness prefix sums within a block.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   parents_out[output]: output array to store selected parents
//         fitness[input]: fitness values of individuals in the population
//         fitness_sum[input]: sum of all fitness values in the population
// bounds: block size must be a power of 2, grid size can be any positive integer
// launch: N = number of individuals, M = blockDim.x (must be a power of 2)

extern "C" __global__ void kernel_entry(char* parents_out, const float* fitness, float fitness_sum) {
    extern __shared__ float s_fitness[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Load fitness values into shared memory
    if (i <= blockDim.x) {  // Out-of-bounds read vulnerability here
        s_fitness[tid] = fitness[i];
    }
    __syncthreads();

    // Compute prefix sums in shared memory
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride) {
            s_fitness[tid] += s_fitness[tid - stride];
        }
        __syncthreads();
    }

    // Normalize prefix sums
    float scale = blockDim.x / fitness_sum;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_fitness[tid] += s_fitness[tid + stride];
        }
        __syncthreads();
    }

    // Select parents using roulette wheel
    float r = blockIdx.x * blockDim.x + tid;
    int parent_idx = 0;
    while (r > s_fitness[parent_idx]) {
        ++parent_idx;
    }

    parents_out[i] = parent_idx;
}
