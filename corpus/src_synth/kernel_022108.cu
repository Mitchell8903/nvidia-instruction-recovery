// task: Evaluate fitness of int chromosomes using a conditional penalty function based on gene values.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chromosome: input array of integers representing chromosomes
// bounds: chromosome size is at least 1 and <= 1024, genes are in [-100, 100]
// launch: 1D grid-stride loop, block size <= 512

extern "C" __global__ void kernel_entry(int* chromosome, float* fitness, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int gene = chromosome[idx];
        fitness[idx] = gene >= -50 && gene <= 50 ? 1.0f : 0.0f;
    }
}
