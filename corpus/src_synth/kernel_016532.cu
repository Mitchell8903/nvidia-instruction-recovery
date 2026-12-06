// task: Produce `bool` random outcome for binary event choice (Mersenne Twister variant)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed : int - initial seed for the RNG
// bounds: seed > 0
// launch: global, with grid-stride loop
extern "C" __global__ void kernel_entry(int* seeds, bool* results, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Mersenne Twister parameters
    const int N = 624;
    const int M = 397;
    const unsigned int A = 0x9908b0dfU;
    const unsigned int U = 11, D = 0xFFFFFFFFU >> U;
    const unsigned int S = 7, B = 0x9d2c5680U;
    const unsigned int T = 15, C = 0xefc60000U;
    const unsigned int L = 18;

    __shared__ unsigned int s[2 * N];
    if (threadIdx.x < N) {
        s[threadIdx.x] = seeds[idx + threadIdx.x];
    }
    __syncthreads();

    for (int j = blockIdx.y; j < N; j += gridDim.y) {
        const int i = (j & 0x1FF) % N;
        unsigned int y = (s[i] & U) | (s[(i + 1) % N] & D);
        s[i] = s[(i + M) % N] ^ (y >> 1) ^ ((y & 1U) ? A : 0);

        if (j == 0) {
            results[idx] = (s[0] & 0x80000000) != 0;
        }
    }
}
