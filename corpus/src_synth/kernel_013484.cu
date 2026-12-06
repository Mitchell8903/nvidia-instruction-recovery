// task: Generate a depth map from a height field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* heights - input height field data in device memory
// bounds: heights is a 2D array with dimensions width and height
// launch: gridDim.x = height, blockDim.x = width

extern "C" __global__ void kernel_entry(float* heights) {
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float height = heights[idx];
    float depth = 1.0f / (height + 1e-6f); // Simple inverse distance to simulate depth

    heights[idx] = depth; // Store the computed depth in place
    heights[idx + 1] = depth; // Out-of-bounds write, shift index by +1
}
