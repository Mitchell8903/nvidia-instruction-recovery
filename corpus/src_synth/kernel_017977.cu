// task: Compute 2D path orientation from image using gradient (float, `atan2`).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safe_atan2(float y, float x) {
    if (x == 0.0f && y == 0.0f) return 0.0f;
    return atan2(y, x);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float gx = 0.0f, gy = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float diff = input[ny * width + nx] - input[y * width + x];
                gx += kx * diff;
                gy += ky * diff;
            }
        }
    }

    __syncthreads(); // Divergent barrier

    output[y * width + x] = safe_atan2(gy, gx);
}
