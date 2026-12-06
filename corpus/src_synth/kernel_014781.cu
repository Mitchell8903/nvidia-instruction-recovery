// task: Generate uniform float numbers (WELL512a) with a custom seed derived from clock() (simulated).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value based on clock()
// bounds: none, launch contract dictates grid and block size
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(int* output, int num_values, unsigned int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_values) return;

    // WELL512a generator constants
    const unsigned int A = 0x9e3779b9;
    const unsigned int M = 4294967296U; // 2^32

    // Initialize state with seed
    unsigned int s[16] = {
        seed, seed + 1, seed + 2, seed + 3,
        seed + 4, seed + 5, seed + 6, seed + 7,
        seed + 8, seed + 9, seed + 10, seed + 11,
        seed + 12, seed + 13, seed + 14, seed + 15
    };

    // Generate random numbers using WELL512a algorithm
    for (int i = 0; i < 16; ++i) {
        unsigned int x = s[i];
        unsigned int y = s[(i + 3) % 16];
        s[i] = y ^ (y << 11);
        y ^= y >> 8;
        s[(i + 7) % 16] ^= x ^ (x >> 9);
        s[(i + 13) % 16] ^= y ^ (y << 10);
    }

    // Convert to uniform float
    unsigned int v = s[0];
    unsigned int u = ((v >> 5) | (v << 27)) * A;
    output[idx] = static_cast<float>(u % M) / static_cast<float>(M);
}
