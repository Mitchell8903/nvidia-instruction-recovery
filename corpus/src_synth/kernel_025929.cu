// task: Generate random booleans and compact an array based on them.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array to compact, output: output array to store compacted elements, flags: boolean array indicating which elements to keep, n: number of elements in the arrays
// bounds: input and output arrays have at least n elements, flags array has at least n elements
// launch: grid size should be 1, block size should match or exceed n

extern "C" __global__ void kernel_entry(char* input, char* output, char* flags, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n && flags[index] != 0) { // Changed '<' to '<='
        output[threadIdx.x] = input[index]; // Unchanged
    }
}
