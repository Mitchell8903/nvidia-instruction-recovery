// task: 2D Trapezoidal Rule for float 2D Gaussian (exp(-(x^2+y^2))) on a grid with shared memory reduction with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y - dimensions of the grid
// bounds: 0 <= x, y < grid_size_x, grid_size_y
// launch: (grid_size_x + 15) / 16 * ((grid_size_y + 15) / 16), 16, 16

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, float* output, float* shared_data) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x_start = bx * 16 + tx;
    const int y_start = by * 16 + ty;

    __shared__ float shared[17][17];

    // Load data into shared memory
    if (x_start < grid_size_x && y_start < grid_size_y) {
        float x = static_cast<float>(x_start);
        float y = static_cast<float>(y_start);
        shared[ty + 1][tx + 1] = exp(-(x * x + y * y));
    } else {
        shared[ty + 1][tx + 1] = 0.0f;
    }

    // Introduce barrier divergence
    if (threadIdx.x < 8) { __syncthreads(); }

    // Trapezoidal rule calculation
    float result = 0.0f;
    for (int i = ty; i < 16; i += blockDim.y) {
        for (int j = tx; j < 16; j += blockDim.x) {
            int x = x_start + j;
            int y = y_start + i;

            if (x == 0 || x == grid_size_x - 1 || y == 0 || y == grid_size_y - 1) {
                result += shared[i + 1][j + 1];
            } else if (i == 0 || i == 15 || j == 0 || j == 15) {
                result += 2.0f * shared[i + 1][j + 1];
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < 8) { __syncthreads(); }

    // Reduce the results in shared memory
    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (ty < s && tx == 0) {
            result += shared[ty + s][tx + 1];
        }
        __syncthreads();
    }

    if (ty == 0 && tx == 0) {
        atomicAdd(output, result);
    }
}
