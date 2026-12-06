// task: Compute reflection strength attribute for 2D data, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data, [x, y]
// bounds: x and y must be non-negative integers
// launch: grid stride loop, bounds checked
extern "C" __global__ void kernel_entry(float* input_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || y < 0) return; // Bounds check

    const float value = input_data[y * blockDim.x + x]; // Original line
    // Vulnerability: out-of-bounds read, change to input_data[y * blockDim.x + x + 1]
    const float reflection_strength = value > 0.5f ? 1.0f : 0.0f;

    __syncthreads();

    input_data[y * blockDim.x + x] = reflection_strength;
}
