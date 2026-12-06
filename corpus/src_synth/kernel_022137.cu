// task: Perform truncation selection, keeping top N% individuals, for int fitness.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   individuals: pointer to int array of fitness values, n_individuals: total number of individuals, top_percentage: percentage of individuals to keep as float
// bounds: individuals must not be null, 0 <= top_percentage <= 1.0, n_individuals > 0
// launch: grid-stride loop over individuals

__device__ int compare(const int* a, const int* b) {
    return *b - *a; // descending order
}

extern "C" __global__ void kernel_entry(int* individuals, int n_individuals, float top_percentage) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_individuals) return;

    __shared__ int sharedIndividuals[256];
    sharedIndividuals[threadIdx.x] = individuals[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedIndividuals[threadIdx.x] = compare(&sharedIndividuals[threadIdx.x * 2], &sharedIndividuals[threadIdx.x * 2 + 1]) > 0 ? sharedIndividuals[threadIdx.x * 2] : sharedIndividuals[threadIdx.x * 2 + 1];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int top_n = n_individuals * top_percentage;
        if (idx < top_n && idx >= n_individuals - top_n) {
            individuals[idx] = sharedIndividuals[0];
        } else {
            individuals[idx + 1] = INT_MIN; // out-of-bounds write
        }
    }
}
