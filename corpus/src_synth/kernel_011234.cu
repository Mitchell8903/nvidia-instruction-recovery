// task: Compute MD5 hash for a fixed-length char array (string hashing).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input char array of length 16
// bounds: none
// launch: grid size must be at least 1, block size can vary but should not exceed 256

extern "C" __global__ void kernel_entry(char* input) {
    unsigned int tid = threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;

    for (unsigned long long i = tid; i < 16; i += stride) {
        // Example operation: convert char to integer and square it
        char value = input[i]; // Read the value
        input[i] = (char)((int)(value) * (int)(value)); // Write the squared value without synchronization
    }
}
