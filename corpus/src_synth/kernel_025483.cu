// task: Perform sparse feature hashing for input preprocessing (char to int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data as char pointers; num_elements: number of elements in each string; output: output hash values as ints; table_size: size of the hash table
// bounds: input and output arrays have at least num_elements * (blockDim.x * gridDim.x) elements; input strings are null-terminated
// launch: 1D block, 1D grid

__device__ int hash_function(const char* str, int seed, int table_size) {
    int hash = seed;
    while (*str != '\0') {
        hash = (hash * 31 + *str) % table_size;
        ++str;
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const char* input, int num_elements, int* output, int table_size, int seed) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements) return;

    const char* str = &input[index + 1]; // Shift read index by +1
    output[index] = hash_function(str, seed, table_size);
}
