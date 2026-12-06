// task: Gaussian mutation on float genes, using a lookup table for pre-computed random samples.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   genes - input/output array of float genes, n_genes - number of genes, lookup - pre-computed random samples, sigma - mutation standard deviation
// bounds: genes must be aligned to 16 bytes, lookup table size is fixed
// launch: grid stride loop over genes

__device__ float gaussian(float x, float sigma) {
    return expf(-0.5f * x * x / (sigma * sigma)) / (sigma * sqrtf(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* genes, int n_genes, const float* lookup, float sigma) {
    long long gene_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene_idx < n_genes) {
        float& gene = genes[gene_idx];
        float sampled_value = lookup[threadIdx.x % 1024]; // Assuming lookup table size is at least 1024
        float mutation = gaussian(sampled_value, sigma);
        gene = mutation; // Injected WAW data race by removing atomicAdd and serializing write
    }
}
