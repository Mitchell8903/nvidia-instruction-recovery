// task: Calculate the average number of distinct genes per int individual.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gene_counts: array of counts of distinct genes per individual (int)
// bounds: gene_counts is at least gridDim.x * blockDim.x elements long
// launch: each thread processes one element in the gene_counts array

__device__ float average_gene_count(int* gene_counts, int idx) {
    return static_cast<float>(gene_counts[idx]) / idx;
}

extern "C" __global__ void kernel_entry(int* gene_counts, float* averages, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        averages[idx] = average_gene_count(gene_counts, idx);
    }
}
