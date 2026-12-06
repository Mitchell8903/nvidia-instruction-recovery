// task: Perform perspective transformation on `float` image.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    const float transform[9],
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float u = transform[0] * x + transform[1] * y + transform[2];
    float v = transform[3] * x + transform[4] * y + transform[5];
    float w = transform[6] * x + transform[7] * y + transform[8];

    if (w == 0.0f) return;

    u /= w;
    v /= w;

    int u_idx = static_cast<int>(u);
    int v_idx = static_cast<int>(v);

    if (u_idx < 0 || u_idx >= width - 1 || v_idx < 0 || v_idx >= height - 1) return;

    float u_frac = u - u_idx;
    float v_frac = v - v_idx;

    output[idx] = input[v_idx * width + u_idx] * (1.0f - u_frac) * (1.0f - v_frac)
                 + input[(v_idx + 1) * width + u_idx] * (1.0f - u_frac) * v_frac
                 + input[v_idx * width + u_idx + 1] * u_frac * (1.0f - v_frac)
                 + input[(v_idx + 1) * width + u_idx + 1] * u_frac * v_frac;
}
