// task: Compute square root reciprocal for normalization (float value, __frsqrt_rn instruction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input float value to compute sqrt reciprocal for normalization
// bounds: 0.0f <= x < inf
// launch: grid-stride loop, one thread per element

__device__ float frsqrt_rn(float x) {
    if (x == 0.0f) return 1.0f; // avoid division by zero
    float recip = __frsqrt_rn(x);
    return recip;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Remove the guard to allow concurrent writes
        output[idx] = frsqrt_rn(input[idx]); // WAW race introduced here
    }
}
