// task: Steffensen's method for float, with a restart mechanism for divergence
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float steffensen(float x, int max_iterations) {
    float fx = x;
    float fxx = fx * fx;
    for (int i = 0; i < max_iterations; ++i) {
        if (fxx == 0.0f) break;
        float correction = fx / (1 - fxx);
        x -= correction;
        fx = x;
        fxx = fx * fx;
        if (isnan(x) || isinf(x)) {
            x = fx; // Restart with the last valid value
            break;
        }
    }
    return x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n, int max_iterations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = steffensen(input[idx], max_iterations);
    }
}
