// task: Generate 256-bit random blinding factor for ECDSA (warp-level)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 32

extern "C" __global__ void kernel_entry(char* output, const char* seed) {
    __shared__ unsigned int shared_memory[SHARED_MEM_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gidx = bid * blockDim.x + tid;

    // Initialize shared memory
    for (int i = 0; i < SHARED_MEM_SIZE; ++i) {
        if (gidx + i < 256) {
            shared_memory[i] = ((unsigned int*)seed)[(gidx + i) / 4];
        } else {
            shared_memory[i] = 0;
        }
    }

    __syncthreads();

    // Generate 256-bit random blinding factor
    unsigned long long result = 0;
    for (int i = 0; i < SHARED_MEM_SIZE; ++i) {
        result |= ((unsigned long long)shared_memory[i] << (32 * i));
    }

    output[bid] = (char)(result & 0xFF); // WAW race here
    output[bid + blockDim.x / 4] = (char)((result >> 8) & 0xFF); // WAW race here
    output[bid + 2 * blockDim.x / 4] = (char)((result >> 16) & 0xFF); // WAW race here
    output[bid + 3 * blockDim.x / 4] = (char)((result >> 24) & 0xFF); // WAW race here
}
