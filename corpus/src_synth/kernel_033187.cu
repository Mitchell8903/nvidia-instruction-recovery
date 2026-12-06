// task: Generate 256-bit random string (ASCII characters) for a password suggestion
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   len - length of the password string to generate
// bounds: len must be a multiple of 32 and at least 1
// launch: gridDim.x * blockDim.x * sizeof(char) must be equal to len

__device__ unsigned int nextRandom(unsigned int seed) {
    return seed * 1664525 + 1013904223;
}

extern "C" __global__ void kernel_entry(char* password, unsigned int* seeds, int len) {
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = 0; i < len / 32; ++i) {
        if (threadId + i * stride >= len) {
            break;
        }

        unsigned int seed = seeds[threadIdx.x];
        // Removed the __syncthreads() here
        for (int j = 0; j < 32; ++j) {
            password[threadId * 32 + j] = 'A' + (seed & 0x1F);
            seed >>= 5;
        }

        seeds[threadIdx.x] = nextRandom(seed); // This write happens before the read
    }

    __syncthreads();
}
