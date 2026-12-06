// task: Compute 2D horizontal advection of temperature using first-order upwind scheme (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, float* out, const int width, const int height, const float dx, const float dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float t_left = in[y * width + x] - in[y * width + x]; // Shifted index by +1
    const float u = dx / dt;
    const float t_out = t_left - u * dt;

    out[y * width + x] = max(0.0f, min(t_out, 1.0f));
}
