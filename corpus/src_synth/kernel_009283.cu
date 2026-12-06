// task: Generate a list of all unique substrings of a given length from a sequence.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void addSubstring(char *result, char *seq, int seqOffset, int subLen) {
    for (int i = 0; i <= subLen; ++i) { // Vulnerability: Out-of-bounds read here
        result[i] = seq[seqOffset + i];
    }
    result[subLen] = '\0';
}

extern "C" __global__ void kernel_entry(char *result, char *seq, int len, int subLen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (len - subLen + 1)) return;

    char *outputOffset = result + idx * (subLen + 1);
    addSubstring(outputOffset, seq, idx, subLen);
}
