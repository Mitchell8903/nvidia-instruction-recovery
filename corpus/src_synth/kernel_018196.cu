// task: Perform Canny edge non-max suppression (float32, 5x5 window, texture reads)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output edge map, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop, shared memory size 256 bytes

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    __shared__ float s_in[5][5];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Load data into shared memory
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            long long nx = x + dx;
            long long ny = y + dy;
            if (nx >= width || ny >= height) s_in[2 + dy][2 + dx] = 0.0f;
            else s_in[2 + dy][2 + dx] = in[ny * width + nx];
        }
    }

    __syncthreads();

    // Non-max suppression
    float center = s_in[2][2];
    bool is_max = true;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            if (s_in[2 + dy][2 + dx] > center) is_max = false;
        }
    }

    if (is_max) out[y * width + x] = center;
    else out[y * width + x] = 0.0f;

    __syncthreads(); // Introduce barrier divergence
}
