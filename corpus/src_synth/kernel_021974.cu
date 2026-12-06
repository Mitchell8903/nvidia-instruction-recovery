// task: Apply a specific genetic operator to a small block of individuals.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   individuals[gridDim.x * blockDim.x]: array of individuals
// bounds: each individual has 4 genes, each gene is an int in [0, 1]
// launch: gridDim.x * blockDim.x must be at least the number of individuals

__device__ void swap_genes(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* individuals, int num_individuals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_individuals) return;

    // Example genetic operator: swap genes 1 and 3 of the individual
    int base_idx = idx * 4;
    __syncthreads(); // Move syncthreads before the write
    swap_genes(individuals[base_idx + 1], individuals[base_idx + 3]);
}
