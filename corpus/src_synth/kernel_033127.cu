// task: Generate 1024-bit random number for RSA key blinding
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned long long random64(unsigned long long seed) {
    return seed * 1103515245 + 12345;
}

extern "C" __global__ void kernel_entry(
    char* output,
    int* seeds
) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long seed = seeds[tid];
    
    unsigned long long random1 = random64(seed);
    unsigned long long random2 = random64(random1);
    unsigned long long random3 = random64(random2);
    unsigned long long random4 = random64(random3);
    unsigned long long random5 = random64(random4);
    unsigned long long random6 = random64(random5);
    unsigned long long random7 = random64(random6);
    unsigned long long random8 = random64(random7);

    output[tid * 16 + 0] = (random1 >> 56) & 0xFF;
    output[tid * 16 + 1] = (random1 >> 48) & 0xFF;
    output[tid * 16 + 2] = (random1 >> 40) & 0xFF;
    output[tid * 16 + 3] = (random1 >> 32) & 0xFF;
    output[tid * 16 + 4] = (random1 >> 24) & 0xFF;
    output[tid * 16 + 5] = (random1 >> 16) & 0xFF;
    output[tid * 16 + 6] = (random1 >> 8) & 0xFF;
    output[tid * 16 + 7] = random1 & 0xFF;

    output[tid * 16 + 8] = (random2 >> 56) & 0xFF;
    output[tid * 16 + 9] = (random2 >> 48) & 0xFF;
    output[tid * 16 + 10] = (random2 >> 40) & 0xFF;
    output[tid * 16 + 11] = (random2 >> 32) & 0xFF;
    output[tid * 16 + 12] = (random2 >> 24) & 0xFF;
    output[tid * 16 + 13] = (random2 >> 16) & 0xFF;
    output[tid * 16 + 14] = (random2 >> 8) & 0xFF;
    output[tid * 16 + 15] = random2 & 0xFF;

    seeds[tid] = random8; // Injected WAW data race here
}
