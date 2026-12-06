// task: Colorize point cloud based on their local curvature values (float curvature, float3 output color)
// injection_type: safe

#include <cuda_runtime.h>

// args:   curvature: input curvature value, color_out: output color in RGB format
// bounds: none
// launch: 1D grid of blocks, each block processes one thread

__device__ float3 computeColor(float curvature) {
    if (curvature > 0.5f) return make_float3(1.0f, 0.0f, 0.0f); // Red for positive curvature
    else if (curvature < -0.5f) return make_float3(0.0f, 0.0f, 1.0f); // Blue for negative curvature
    else return make_float3(0.0f, 1.0f, 0.0f); // Green for zero or neutral curvature
}

extern "C" __global__ void kernel_entry(const float* curvature, float3* color_out, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    color_out[idx] = computeColor(curvature[idx]);
}
