// task: Generate uniform float numbers (LCG) vectorized by 4 per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

#define LCG_A 1664525
#define LCG_C 1013904223
#define LCG_M 2147483647

extern "C" __global__ void kernel_entry(float* out, long long seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = idx; i <= stride; i += blockDim.x * gridDim.x) { // Change < to <=
        unsigned int state = seed + i;
        out[i] = static_cast<float>((LCG_A * state + LCG_C) % LCG_M) / LCG_M;
    }
}
