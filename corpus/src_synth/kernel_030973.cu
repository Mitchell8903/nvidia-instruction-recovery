// task: Radon transform forward (linear), single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[]: input data (2D array)
// bounds: width > 0, height > 0
// launch: threads per block (16, 16), grid size ((width + 15) / 16, (height + 15) / 16)

extern "C" __global__ void kernel_entry(float* x, float* y, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int global_x = tx + bx * blockDim.x;
    const int global_y = ty + by * blockDim.y;

    if (global_x >= width || global_y >= height) {
        return;
    }

    float sum = 0.0f;

    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            const float dx = static_cast<float>(i - global_x);
            const float dy = static_cast<float>(j - global_y);
            const float distance = sqrtf(dx * dx + dy * dy);
            if (distance != 0.0f && tx < 8) { // Divergent condition
                sum += x[i * height + j] / distance;
            }
        }
    }

    y[global_x * height + global_y] = sum;
}
