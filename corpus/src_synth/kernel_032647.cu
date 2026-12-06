// task: SMILES string encoding (int, character to integer mapping)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input char array; output: pointer to output int array; size: number of elements in the arrays
// bounds: 0 <= i < size, where 0 <= i < size is the index for both input and output arrays
// launch: kernel should be launched with at least one block containing enough threads to process all elements

__device__ int char_to_int(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return 10 + (c - 'A');
    if (c == '+' || c == '-' || c == '.' || c == '/') return 36;
    return -1; // Error code for invalid character
}

extern "C" __global__ void kernel_entry(const char* input, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Out-of-bounds write vulnerability
        output[idx] = char_to_int(input[idx]);
    }
}
