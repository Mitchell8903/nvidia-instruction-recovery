// task: Convert a BCF (binary VCF) block to VCF ASCII format.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputBCF: pointer to BCF data, outputVCF: pointer to VCF buffer, length: number of bytes in BCF block
// bounds: inputBCF is a valid pointer to a BCF block of size 'length', outputVCF has sufficient space for the resulting VCF string
// launch: grid-stride loop over BCF data, each thread handles one byte of the BCF block

extern "C" __global__ void kernel_entry(char* inputBCF, char* outputVCF, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Example transformation: each byte in BCF is converted to its ASCII representation
    outputVCF[idx] = static_cast<char>(inputBCF[idx]);
}
