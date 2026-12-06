// task: Apply ghost cell values for stencil computation (float, shared memory, halo exchange simulation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ghost_cells - pointer to ghost cell values, float*
//         data        - pointer to main data array, float*
//         width       - width of the grid in cells, int
//         height      - height of the grid in cells, int
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* ghost_cells, float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    __shared__ float s_data[32][32];

    // Load data into shared memory with bounds checking
    int sx = threadIdx.x + blockIdx.x * blockDim.x;
    int sy = threadIdx.y + blockIdx.y * blockDim.y;

    if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
        s_data[threadIdx.y][threadIdx.x] = data[sy * width + sx];
    } else {
        s_data[threadIdx.y][threadIdx.x] = ghost_cells[(sy % height) * width + (sx % width)];
    }

    __syncthreads();

    // Perform stencil computation using shared memory
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float result = 0.25f * (s_data[threadIdx.y][threadIdx.x - 1] +
                                s_data[threadIdx.y][threadIdx.x + 1] +
                                s_data[threadIdx.y - 1][threadIdx.x] +
                                s_data[threadIdx.y + 1][threadIdx.x]);
        data[y * width + x] = result;
    }
}
