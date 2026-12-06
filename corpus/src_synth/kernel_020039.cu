// task: Evaluate electron-nuclear cusp conditions (float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float compute_cusp(float x) {
    if (x > 0.0f && x < 1.0f) {
        return -6.0f * pow(x, 4.0f);
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* results, const float* positions, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) {
        return;
    }

    float x = positions[idx];
    results[idx] = compute_cusp(x);
}
