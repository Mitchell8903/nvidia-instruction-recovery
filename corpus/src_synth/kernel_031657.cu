// task: Contingency screening (fast approximation of violations, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input data array, float*
// bounds: N > 0, block_size > 0, grid_stride > 0
// launch: N * grid_stride must be divisible by blockDim.x

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        // Example operation: check if the value is within a certain range
        if (distance(in_data[idx], 0.5f) > 0.1f) {
            out_data[idx] = 1.0f; // Mark as violation
        } else {
            out_data[idx] = 0.0f; // No violation
        }
        idx += blockDim.x * gridDim.x;
    }
}
