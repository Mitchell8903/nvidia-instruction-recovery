// task: Float 1D Linear Interpolation
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float x, float y, float t, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only interpolate between x and y

    float linear_interpolation = x * (1.0f - t) + y * t;
    result[0] = linear_interpolation; // Out-of-bounds write: result[0] instead of result[idx]
}
