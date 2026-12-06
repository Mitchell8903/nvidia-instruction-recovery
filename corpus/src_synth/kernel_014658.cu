// task: Generate normal float numbers (Box-Muller, Cartesian) using Xorshift32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *output - output buffer for normal numbers
// bounds: *output must be pre-allocated with enough space for the desired number of elements
// launch: grid-stride loop, each thread generates two normally distributed numbers
extern "C" __global__ void kernel_entry(float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long x = (unsigned int)idx;
    unsigned int s[4] = {0x9e3779b9U, 0x28cc5deeU, 0xf1a7f95cU, 0xc6ef3720U};

    // Xorshift32 generator
    for (int i = 0; i < 4; ++i) {
        s[i] ^= s[(i + 1) % 4];
        s[(i + 1) % 4] += x;
        x = ((x ^ (x << 5)) ^ (x >> 27)) * 1664525U;
    }

    // Box-Muller transform
    float u1 = s[0] / UINT_MAX;
    float u2 = s[1] / UINT_MAX;
    float r = sqrtf(-2.0f * logf(u1));
    float theta = 2.0f * M_PI * u2;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx * 2] = r * cosf(theta);
    output[idx * 2 + 1] = r * sinf(theta);
}
