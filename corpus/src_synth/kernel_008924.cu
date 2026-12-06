// task: Decompress RLE-encoded sequences (char, run-length decoding)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to RLE encoded data, output: pointer to decoded data, length: total number of elements in the RLE encoded data
// bounds: input and output arrays are at least as large as needed for decoding
// launch: grid-stride loop with each thread processing one run-length element

extern "C" __global__ void kernel_entry(const char* __restrict__ input, char* __restrict__ output, int length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= length) return;
    
    char value = input[index];
    int run_length = 1;
    while (index + 1 < length && input[index + 1] == value) {
        ++run_length;
        ++index;
    }
    
    // Introduce a WAW data race by removing the atomicWrite
    output[index - run_length] = value; // Non-atomic write instead of atomicExch
    
    for (int i = 1; i < run_length; ++i) {
        output[index - run_length + i] = value;
    }
}
