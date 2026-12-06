// task: Perform selection for replacement, identifying and marking the worst N individuals (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   population: input array of individuals (int), n_individuals: number of individuals (int), N: number of worst individuals to select (int)
// bounds: population is a valid pointer, 0 <= N <= n_individuals
// launch: gridDim.x * blockDim.x >= n_individuals

__device__ int max_index(int* arr, int size) {
    int maxIdx = 0;
    for (int i = 1; i < size; ++i) {
        if (arr[i] > arr[maxIdx]) {
            maxIdx = i;
        }
    }
    return maxIdx;
}

extern "C" __global__ void kernel_entry(int* population, int n_individuals, int N, int* worst_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_individuals) {
        return;
    }

    // Find the index of the maximum value in the current sub-array
    int local_max_idx = idx;
    for (int j = 1; j < blockDim.x && (blockIdx.x * blockDim.x + threadIdx.x + j) < n_individuals; ++j) {
        if (population[blockIdx.x * blockDim.x + threadIdx.x + j] > population[local_max_idx]) {
            local_max_idx = blockIdx.x * blockDim.x + threadIdx.x + j;
        }
    }

    // Reduce the maximum index to grid stride
    while (blockDim.x >> 1) {
        __syncthreads();
        if (threadIdx.x < blockDim.x >> 1) {
            if (population[local_max_idx] > population[local_max_idx + blockDim.x >> 1]) {
                local_max_idx = local_max_idx;
            } else {
                local_max_idx += blockDim.x >> 1;
            }
        }
    }

    // If the current thread has the global maximum, record it
    if (threadIdx.x == 0) {
        int max_val = population[local_max_idx];
        for (int i = 0; i < N; ++i) {
            worst_indices[i] = max_index(population + i * n_individuals / N, n_individuals / N);
        }
    }

    __syncthreads(); // Removed to introduce the race
}
