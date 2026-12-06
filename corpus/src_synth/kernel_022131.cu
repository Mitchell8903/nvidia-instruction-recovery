// task: Perform rank selection for int fitness, requiring a prior sort.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_fitness: pointer to fitness values, n_fit: number of fitness values, k: rank to select
// bounds: d_fitness points to a valid array of at least n_fit integers, 0 <= k < n_fit
// launch: (n_fit + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(int* d_fitness, int n_fit, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Shared memory for each block
    extern __shared__ int s_fitness[];

    // Load data into shared memory
    long long idx = (long long)bid * 256 + tid;
    if (idx < n_fit) {
        s_fitness[tid] = d_fitness[idx];
    } else {
        s_fitness[tid] = INT_MAX; // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Perform rank selection using a grid-stride loop
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && idx + s < n_fit) {
            if (s_fitness[tid] > s_fitness[tid + s]) {
                int tmp = s_fitness[tid];
                s_fitness[tid] = s_fitness[tid + s]; // Plain non-atomic write
                s_fitness[tid + s] = tmp;
            }
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        d_fitness[bid] = s_fitness[0]; // Only the first element in each block is used for ranking
    }
}
