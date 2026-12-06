// task: Forward modeling acoustic 2D (time domain), single precision, using shared memory for stencil
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array of size [grid_size_y][grid_size_x]
// bounds: grid_size_x and grid_size_y must be multiples of blockDim.x and blockDim.y respectively
// launch: gridDim.x * blockDim.x = grid_size_x, gridDim.y * blockDim.y = grid_size_y

__device__ float stencil_2d(float* in_data, int x, int y, int width, int height) {
    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                result += in_data[ny * width + nx];
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int grid_size_x, int grid_size_y) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int width = grid_size_x;
    const int height = grid_size_y;

    __shared__ float shared_data[17 * 17];

    int global_x = bx * blockDim.x + tx;
    int global_y = by * blockDim.y + ty;

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = global_x + i;
            int ny = global_y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared_data[(i + 1) * 17 + (j + 1)] = in_data[ny * width + nx];
            } else {
                shared_data[(i + 1) * 17 + (j + 1)] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Apply stencil operation
    if (global_x < width && global_y < height) {
        out_data[global_y * width + global_x] = stencil_2d(shared_data, tx, ty, 17, 17);
    }
}
