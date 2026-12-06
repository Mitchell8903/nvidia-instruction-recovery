// task: Windowed sum of IxIt product (float, 3x3 window, cooperative groups)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    __shared__ float sdata[3][3];
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row < 0 || row >= height || col < 0 || col >= width) {
        return;
    }

    // Load data into shared memory
    sdata[threadIdx.y][threadIdx.x] = input[row * width + col];
    __syncthreads();

    // Windowed sum of IxIt product
    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int r = row + i;
            int c = col + j;

            // Bounds check within the window
            if (r >= 0 && r < height && c >= 0 && c < width) {
                result += sdata[r % 3][c % 3]; // Removed atomicAdd, simplified to plain write
            }
        }
    }

    output[row * width + col] = result;
}
