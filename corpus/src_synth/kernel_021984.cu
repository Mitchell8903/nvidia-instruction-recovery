// task: Perform a block-level sum of specific gene values across individuals.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (input): pointer to gene values, n_genes (input): number of genes, n_individuals (input): number of individuals, result (output): pointer to block-level sums
// bounds: n_genes > 0, n_individuals > 0, data is aligned on 256 bytes
// launch: gridDim.x = ceil(n_individuals / blockDim.x), blockDim.x <= 256

__device__ float sum_values(const float* values, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += values[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int n_genes, int n_individuals, float* result) {
    const int individual_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (individual_id >= n_individuals) return;

    float sum = 0.0f;
    for (int gene_id = 0; gene_id < n_genes; ++gene_id) {
        const long long offset = static_cast<long long>(gene_id) * n_individuals + individual_id;
        if (offset < n_genes * n_individuals) { // Remove this check
            sum += data[offset];
        }
    }
    result[individual_id] = sum;
}
