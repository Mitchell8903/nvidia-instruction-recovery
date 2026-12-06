// task: Generate uniform float numbers (WELL512a) for random walk path generation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: Initial seed for the WELL512a generator (int)
// bounds: seed must be a valid integer, grid/block sizes positive integers
// launch: 1 block, 512 threads

extern "C" __global__ void kernel_entry(int seed) {
    __shared__ int s[16];

    // Initialize shared memory
    long long tid = threadIdx.x;
    if (tid < 4) {
        s[tid] = seed + tid * 4;
    }
    __syncthreads();

    // WELL512a constants
    const unsigned int m1 = 0xda3e39cb, m2 = 0x8b64dcb7, r = 32;

    for (int i = 0; i < 1024; ++i) {
        long long index = tid + i * blockDim.x;
        // OOB read vulnerability
        if (index <= 512) { // Change to if (index < 512)
            // WELL512a algorithm
            unsigned int a = s[(tid + r - 3) & 3];
            unsigned int b = s[tid];
            unsigned int c = s[(tid + 1) & 3];
            unsigned int d = s[(tid + 2) & 3];

            s[tid] = b ^ (b << 9) ^ m1;
            a ^= a >> 15;
            b ^= a ^ (a << 7) ^ m2;

            // Generate uniform float
            float result = ((s[tid] ^ (s[tid] >> 8)) * 0x1.0p-24f);
            __syncthreads();
        }
    }
}
