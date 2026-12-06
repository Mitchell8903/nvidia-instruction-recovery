// task: Generate random ints for creating a random forest split.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed value for the PRNG
// bounds: none
// launch: grid-stride loop, one thread per block

extern "C" __global__ void kernel_entry(int* output, int size, unsigned int seed) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    // Initialize PRNG state
    unsigned int s[4];
    s[0] = seed + 2166136261u * (unsigned int)tid;
    s[1] = seed + 1166136261u * (unsigned int)tid;
    s[2] = seed + 582937222u * (unsigned int)tid;
    s[3] = seed + 416963039u * (unsigned int)tid;

    // Generate random integer using a simple PRNG
    unsigned int a = s[0];
    a ^= a << 16;
    a ^= a >> 5;
    a ^= a << 14;
    unsigned int b = s[1];
    b ^= b << 13;
    b ^= b >> 17;
    b ^= b << 5;
    unsigned int c = s[2];
    c ^= c << 12;
    c ^= c >> 26;
    c ^= c << 4;
    unsigned int d = s[3];
    d ^= d << 29;
    d ^= d >> 16;
    d ^= d << 17;

    // Combine results to form a random integer
    if (tid % 2 == 0) {
        __syncthreads();
    }
    output[tid] = (a + b + c + d) % size;
}
