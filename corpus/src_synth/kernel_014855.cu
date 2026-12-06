// task: Generate uniform float numbers (LCG) to generate values in a custom non-uniform distribution using inverse CDF.
// injection_type: safe

// args:   seed: initial seed for LCG, n: number of elements to generate
// bounds: none
// launch: grid-stride loop, 1 block per element

#include <cuda_runtime.h>

__device__ float inverse_cdf(float u) {
    // Example CDF function: linear transformation from [0,1] to [2,5]
    return 2.0f + 3.0f * u;
}

extern "C" __global__ void kernel_entry(char* output, char seed, short n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    unsigned int s = *(unsigned int*)&seed;
    for (int i = 0; i < 32; ++i) { // LCG parameters: m=2^32, a=1664525, c=1013904223
        s = (s * 1664525 + 1013904223) % 4294967296U;
    }
    float random = *(float*)&s;

    float u = random;
    float result = inverse_cdf(u);

    output[index] = *reinterpret_cast<char*>(&result);
}
