// task: Compute `float` ocean deep convection trigger function.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T - temperature at depth
// bounds: T is a 2D array of floats, accessed with (x, y)
// launch: Grid size should match or exceed dimensions of T

__device__ float deep_convection_trigger(float T, float threshold) {
    return T < threshold ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x * blockDim.x && y < gridDim.y * blockDim.y) {
        long long idx = static_cast<long long>(y) * static_cast<long long>(gridDim.x * blockDim.x) + x;
        output[idx] = deep_convection_trigger(input[idx], threshold);
        output[idx + 1] = 0.0f; // OOB WRITE
    }
}
