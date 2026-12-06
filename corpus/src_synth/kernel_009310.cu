// task: Estimate heterozygosity from genotype calls, `float` output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   g: input genotype calls (char), n: number of samples, ploidy: ploidy level
// bounds: 0 <= g[i] < ploidy for all i, ploidy > 1
// launch: grid-stride loop over all samples

__device__ float estimateHeterozygosity(char* g, int n, int ploidy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return 0.0f;

    char genotype = g[idx];
    float heterozygosity = 0.0f;

    for (int i = 1; i < ploidy; ++i) {
        int alleleIdx = idx * ploidy + i; // oob read here
        if (alleleIdx >= n * ploidy) break;
        if (genotype != g[alleleIdx]) heterozygosity += 1.0f;
    }

    return heterozygosity / ploidy;
}

extern "C" __global__ void kernel_entry(char* genotypes, float* results, int n, int ploidy) {
    float heterozygosity = estimateHeterozygosity(genotypes + blockIdx.x * blockDim.x * ploidy, n, ploidy);
    results[blockIdx.x * blockDim.x + threadIdx.x] = heterozygosity;
}
