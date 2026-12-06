// task: Convert VCF ASCII format to a BCF (binary VCF) block.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* vcf_data, char* bcf_data, int vcf_size, int bcf_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vcf_size) return;

    // Example operation: convert ASCII to BCF format
    char ascii_char = vcf_data[idx];
    bcf_data[idx] = ascii_char == 'A' ? 0 : (ascii_char == 'C' ? 1 : (ascii_char == 'G' ? 2 : 3));
}
