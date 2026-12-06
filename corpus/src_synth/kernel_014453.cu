// task: 2D inverse Db2 DWT with non-power-of-two dimensions (float, column-wise)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input 2D array, out_data: output 2D array, width: width of the array, height: height of the array
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];

    // Load data into shared memory
    for (int i = 0; i < 16; ++i) {
        int idx = x * 16 + i;
        if (idx < width && y * 16 + i < height) {
            shared[y * 16 + i][x] = in_data[idx];
        } else {
            shared[y * 16 + i][x] = 0.0f; // Bounds check
        }
    }

    __syncthreads();

    // Perform inverse Db2 DWT on the shared data
    for (int s = 8; s >= 1; s >>= 1) {
        for (int i = 0; i < 16; ++i) {
            int j = 2 * i;
            if (j < 16 && x + s <= width) {
                float a = shared[y][x];
                float b = shared[y][x + s];
                shared[y][x] = a - b / 2.0f;
                shared[y][x + s] = a + b / 2.0f;
            }
        }

        __syncthreads();
    }

    // Write the result back to global memory
    if (x < width && y < height) {
        out_data[x * height + y] = shared[y][x];
    }
}
