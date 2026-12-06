// task: Pre-process ChIP-seq reads: remove unmapped, duplicates, low quality reads.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input:  pointer to char array of input reads
// bounds: input size is known at runtime
// launch: grid-stride loop, block size flexible, grid size determined by input size

extern "C" __global__ void kernel_entry(char* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_reads = gridDim.x * blockDim.x;

    for (; idx < total_reads; idx += blockDim.x * gridDim.x) {
        // Bounds check
        if (idx >= total_reads || input[idx] == '\0') break;

        // Example operation: remove unmapped reads
        if ((input[idx] & 1) != 0) continue;

        // Example operation: remove duplicates
        int j = idx - blockDim.x;
        for (; j >= 0; j -= blockDim.x) {
            if (j < 0 || input[j] == '\0') break;
            if (input[idx] == input[j]) {
                input[idx] = '\0';
                break;
            }
        }

        // Example operation: remove low quality reads
        if ((input[idx] & 2) != 0) continue;

        // Optional: additional operations can be added here
    }
}
