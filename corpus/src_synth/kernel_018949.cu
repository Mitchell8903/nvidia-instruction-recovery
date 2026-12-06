// task: Windowed sum of Iy_squared (float, 3x3 window, shared memory tiling)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Iy_squared, float* output, int width, int height) {
    const int window_size = 3;
    const int half_window = window_size / 2;

    __shared__ float shared_memory[window_size][window_size];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    for (int i = -half_window; i <= half_window; ++i) {
        for (int j = -half_window; j <= half_window; ++j) {
            int r = row + i;
            int c = col + j;
            if (r >= 0 && r < height && c >= 0 && c < width) {
                shared_memory[i + half_window][j + half_window] = Iy_squared[r * width + c];
            } else {
                shared_memory[i + half_window][j + half_window] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Compute windowed sum
    float sum = 0.0f;
    for (int i = -half_window; i <= half_window; ++i) {
        for (int j = -half_window; j <= half_window; ++j) {
            sum += shared_memory[i + half_window][j + half_window]; // Out-of-bounds read
        }
    }

    // Write result to output
    if (row < height && col < width) {
        output[row * width + col] = sum;
    }
}
