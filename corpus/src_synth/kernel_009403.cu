// task: Calculate allele balance for heterozygous SNPs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* genotypes - input array of genotype probabilities (3 floats per SNP)
// bounds: gridDim.x * blockDim.x should be at least equal to the number of SNPs
// launch: 1D launch with one block per SNP, each block processes one SNP

__device__ __forceinline__ float calculate_allele_balance(float g0, float g1, float g2) {
    if (g0 + g2 == 0.0f) return 0.0f; // Avoid division by zero
    return (g1 / (g0 + g2)) * 100.0f;
}

extern "C" __global__ void kernel_entry(float* genotypes, float* allele_balances, int num_snps) {
    const long long snp_idx = blockIdx.x;
    if (snp_idx >= static_cast<long long>(num_snps)) return;

    // Read genotype probabilities
    const float g0 = genotypes[snp_idx * 3 + 0];
    const float g1 = genotypes[snp_idx * 3 + 1];
    const float g2 = genotypes[snp_idx * 3 + 2];

    // Calculate allele balance and store result
    if (threadIdx.x == 0) {
        const float allele_balance = calculate_allele_balance(g0, g1, g2);
        allele_balances[snp_idx] = allele_balance;
    }
}
