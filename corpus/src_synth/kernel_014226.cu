// task: 2D inverse Db2 DWT with symmetric boundary conditions (float, column-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16];

    // Load data into shared memory
    int index = y * width + x;
    shared[threadIdx.y * blockDim.x + threadIdx.x] = input[index];
    __syncthreads();

    // Inverse 2D DWT with symmetric boundary conditions (column-wise)
    if (x < width && y < height) {
        float a1 = shared[(threadIdx.y - 1 + blockDim.y) % blockDim.y * blockDim.x + threadIdx.x];
        float b1 = shared[threadIdx.y * blockDim.x + threadIdx.x];
        float c1 = shared[(threadIdx.y + 1) % blockDim.y * blockDim.x + threadIdx.x];

        output[index] = 0.5f * (a1 - c1 + 2.0f * b1);
    }
}
