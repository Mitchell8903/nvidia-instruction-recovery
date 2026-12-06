// task: Warp image using affine transform (float, 2x3 matrix, bilinear)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src, int rows, int cols, float* transform, float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= cols || y >= rows) return;

    float x_src = 0.0f, y_src = 0.0f;
    x_src = transform[0] * x + transform[1] * y + transform[2];
    y_src = transform[3] * x + transform[4] * y + transform[5];

    const int x_int = static_cast<int>(floor(x_src));
    const int y_int = static_cast<int>(floor(y_src));

    if (x_int < 0 || x_int >= cols - 1 || y_int < 0 || y_int >= rows - 1) return;

    float dx = x_src - x_int;
    float dy = y_src - y_int;

    const int idx1 = y_int * cols + x_int;
    const int idx2 = idx1 + 1;
    const int idx3 = (y_int + 1) * cols + x_int;
    const int idx4 = idx3 + 1;

    float v1 = src[idx1];
    float v2 = src[idx2];
    float v3 = src[idx3];
    float v4 = src[idx4];

    float v = v1 * (1.0f - dx) * (1.0f - dy) +
              v2 * dx * (1.0f - dy) +
              v3 * (1.0f - dx) * dy +
              v4 * dx * dy;

    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence

    dst[y * cols + x] = v;
}
