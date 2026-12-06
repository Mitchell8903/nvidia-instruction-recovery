// task: Generate uniform float numbers (SFMT19937) into shared memory per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed for SFMT19937, n: number of floats to generate
// bounds: n must be <= 624 (SFMT19937 state size)
// launch: grid stride loop; block size <= 624
extern "C" __global__ void kernel_entry(unsigned int seed, float *out, int n) {
    extern __shared__ unsigned int sfmt[];

    // Initialize SFMT with the given seed
    if (threadIdx.x < 624) {
        sfmt[threadIdx.x] = seed + threadIdx.x;
    }
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
        int idx = i % 624;

        // SFMT19937 main loop
        unsigned int a, b, y;
        int j;
        do {
            a = sfmt[idx];
            b = sfmt[(idx + 389) % 624];
            y = (a ^ (b >> 27)) * 1664525UL;
            sfmt[idx] = b ^ (y << (0 - (int)(b & 0x3F)));
            idx++;
        } while ((idx %= 624) != 0);

        // Store the result
        if (i < n) {
            out[i] = float(y) / 4294967295.0f; // Normalize to [0, 1)
        }
    }
}
