// task: Perform uniform selection of int individuals, out-of-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   individuals: input array of integers, n_individuals: number of individuals
// bounds: 0 <= i < n_individuals for valid indices
// launch: grid stride loop, block size must be at least 1

__device__ int select_individual(int* individuals, long long n_individuals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_individuals) return -1; // Bounds check
    return individuals[idx];
}

extern "C" __global__ void kernel_entry(int* output, int* individuals, long long n_individuals) {
    int selected = select_individual(individuals, n_individuals);
    if (selected != -1) {
        *output += 1; // Non-atomic write instead of atomicAdd
    }
}
