// task: Motion vector field regularization using optical flow (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    float lambda
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Ensure we stay within bounds
    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        output[idx] = input[idx];
        return;
    }

    float u = input[idx + width];
    float v = input[idx + 1];

    // Apply regularization
    output[idx + width] = u;  // Move this line below the clamp calls
    output[idx] = v;

    // Clamp values to avoid divergence
    u = clamp(u, -1.0f, 1.0f);
    v = clamp(v, -1.0f, 1.0f);
}
