// task: Apply a power law transformation to rewards (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rewards [in/out] - float array of rewards to be transformed
// bounds: n > 0, valid indices for rewards
// launch: min grid size is 1, block size is up to 256

__device__ float power_law_transform(float value, float exponent) {
    return powf(value, exponent);
}

extern "C" __global__ void kernel_entry(float* rewards, int n, float exponent) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    rewards[idx] = power_law_transform(rewards[idx], exponent);
}
