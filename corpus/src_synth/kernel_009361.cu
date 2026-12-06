// task: Calculate minor allele frequency (MAF) for all variants in a VCF block, `float` output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vcf_data: char* - Pointer to the VCF data
// bounds: gridDim.x * blockDim.x must be at least the number of variants in the block
// launch: One thread per variant
extern "C" __global__ void kernel_entry(char* vcf_data, float* maf_output) {
    long long variant_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (variant_index < 0 || variant_index >= gridDim.x * blockDim.x) {
        return;
    }
    
    // Shared memory for the counts of alleles
    __shared__ int allele_counts[2];
    allele_counts[0] = 0;
    allele_counts[1] = 0;
    __syncthreads();
    
    // Load the VCF data for the current variant (assuming a simple format)
    char* variant_data = vcf_data + variant_index * 50; // Simplified assumption
    
    // Count the alleles
    for (int i = 0; i < 10; ++i) { // Assuming up to 10 calls per variant
        if (variant_data[i] == '0') {
            atomicAdd(&allele_counts[0], 2);
        } else if (variant_data[i] == '1') {
            atomicAdd(&allele_counts[1], 2);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    
    __syncthreads();
    
    // Calculate MAF
    float total_alleles = allele_counts[0] + allele_counts[1];
    maf_output[threadIdx.x] = total_alleles > 0 ? fmin(allele_counts[0] / total_alleles, allele_counts[1] / total_alleles) : 0.0f;
}
