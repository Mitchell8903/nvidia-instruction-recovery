// task: Generate 1024-bit random integer with specific bit patterns (for RSA candidate)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bits: number of bits in the random number, seed: initial seed value for randomness
// bounds: bits must be a multiple of 32 and less than or equal to 1024
// launch: gridDim.x * blockDim.x must be at least bits / 32

extern "C" __global__ void kernel_entry(int* output, int bits, unsigned int seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;

    // Ensure bounds
    if (bits % 32 != 0 || bits > 1024) return;

    // Initialize output array index
    long long globalIndex = static_cast<long long>(bid) * blockDim.x + tid;
    if (globalIndex >= bits / 32) return;

    unsigned int* outPtr = reinterpret_cast<unsigned int*>(output);
    outPtr[globalIndex] = seed ^ (static_cast<unsigned int>(tid) << 16);

    // Introduce barrier divergence
    if (tid < 32) {
        __syncthreads();
    }

    // Fill remaining bits
    for (int i = tid + 1; i < 32; ++i) {
        unsigned int bit = ((outPtr[globalIndex] >> i) & 1u);
        outPtr[globalIndex] |= static_cast<unsigned int>(bit) << (32 - i);
    }
}
