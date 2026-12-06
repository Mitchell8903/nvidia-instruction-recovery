// task: Reconstruct Block (int) using shared memory for neighbor pixels and current residual
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, width: width of the input image, height: height of the input image, output: output image data, residual: residual data
// bounds: 0 <= x < width, 0 <= y < height, 0 <= i < 3 (RGB channels)
// launch: (blockDim.x, blockDim.y, 1), (gridDim.x, gridDim.y, 1)

extern "C" __global__ void kernel_entry(int* input, int width, int height, int* output, float* residual) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int shared[3][17]; // 15 neighbors plus current pixel

    const long long idx = static_cast<long long>(y) * width + x;
    const long long neighbor_base_idx = idx - width * blockDim.y * gridDim.x; // Start of the neighborhood in global memory

    // Load current and neighboring pixels into shared memory
    for (int i = 0; i < 3; ++i) {
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    shared[i][dx + 8] = input[static_cast<int>(ny * width + nx)];
                } else {
                    shared[i][dx + 8] = 0; // Boundary condition
                }
            }
        }
    }

    __syncthreads(); // Ensure all threads have finished loading into shared memory

    // Reconstruct the current pixel using the neighbors and residual
    for (int i = 0; i < 3; ++i) {
        float reconstructed_value = 0.0f;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                reconstructed_value += shared[i][dx + 8] * residual[static_cast<int>((y + dy) * width + x + dx)];
            }
        }
        output[idx + i] = static_cast<int>(reconstructed_value);
    }
}
