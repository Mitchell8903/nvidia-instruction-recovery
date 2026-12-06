// task: Generate uniform int8 numbers (Xorshift32) for texture generation (e.g., noise texture).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned char* output, unsigned int seed) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long x = seed;

    // Xorshift32 algorithm
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    output[index] = (unsigned char)x; // Remove __syncthreads() here
}
