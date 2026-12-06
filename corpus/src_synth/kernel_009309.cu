// task: Compute allele frequencies across samples for a VCF block, `float` output.
// injection_type: safe

#include <cuda_runtime.h>

// args:   vcf_data: input char* containing VCF data in binary format
// bounds: Each sample has at least 2 alleles (0/1)
// launch: Grid stride loop, block size must be even

__device__ float calculateFrequency(int allele) {
    int count = __popc(allele);
    return static_cast<float>(count) / 2;
}

extern "C" __global__ void kernel_entry(const char* vcf_data, float* output, int sample_count) {
    const long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= sample_count) return;

    // Extract alleles for the current sample
    unsigned short allele0 = *(unsigned short*)&vcf_data[sample_idx * 4];
    unsigned short allele1 = *(unsigned short*)&vcf_data[sample_idx * 4 + 2];

    // Calculate frequencies
    float freq0 = calculateFrequency(allele0);
    float freq1 = calculateFrequency(allele1);

    // Store results in output array
    output[sample_idx * 2] = freq0;
    output[sample_idx * 2 + 1] = freq1;

    __syncthreads();
}
