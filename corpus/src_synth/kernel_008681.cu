// task: Temporal average filter 3 frames (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float compute_average(float a, float b, float c) {
    return (a + b + c) / 3.0f;
}

extern "C" __global__ void kernel_entry(
    const float* in,
    float* out,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    float a, b, c;
    if (idx > 0 && idx < width * height - 1) {
        a = in[idx - 1];
        __syncthreads(); // Missing synchronization barrier
        b = in[idx];
        c = in[idx + 1];
    } else {
        a = 0.0f; // Handle edge cases by clamping to zero
        b = in[idx];
        c = 0.0f;
    }

    out[idx] = compute_average(a, b, c);
}
