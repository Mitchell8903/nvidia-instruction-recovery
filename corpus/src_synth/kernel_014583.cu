// task: Generate uniform float numbers (Mersenne Twister MT19937) with global memory state array.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, unsigned int* state, size_t count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Mersenne Twister MT19937 constants
    const unsigned int w = 32u;
    const unsigned int n = 624u;
    const unsigned int m = 397u;
    const unsigned int r = 31u;
    const unsigned long long a = 0x9908b0dfull;

    // State variables
    static __shared__ unsigned int s[n];
    if (threadIdx.x < n) {
        s[threadIdx.x] = state[idx * n + threadIdx.x];
    }
    __syncthreads();

    for (int i = 0; i < n - 1; ++i) {
        unsigned int y = (s[i] & 0x80000000u) | (s[(i + 1) % n] & 0x7fffffffu);
        s[i] = s[(i + m) % n] ^ (y >> 1u) ^ ((-(int)(y & 1)) & a);
    }
    unsigned int y = (s[n - 1] & 0x80000000u) | (s[0] & 0x7fffffffu);
    s[n - 1] = s[m - 1] ^ (y >> 1u) ^ ((-(int)(y & 1)) & a);

    // Tempering
    unsigned int y2 = y;
    y2 ^= y2 >> r;
    y2 ^= y2 << 7u & 0x9d2c5680u;
    y2 ^= y2 << 15u & 0xefc60000u;
    y2 ^= y2 >> 18u;

    output[idx] = static_cast<float>(y2) * (1.0f / 4294967296.0f);
}
