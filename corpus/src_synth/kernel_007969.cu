// task: Calculate Prewitt Y gradient for float image
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared_input[16][16];
    shared_input[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    if (threadIdx.x == 0 || threadIdx.x == blockDim.x - 1 || 
        threadIdx.y == 0 || threadIdx.y == blockDim.y - 1) {
        return;
    }

    float gx = (shared_input[threadIdx.y + 1][threadIdx.x - 1] +
                shared_input[threadIdx.y + 1][threadIdx.x] +
                shared_input[threadIdx.y + 1][threadIdx.x + 1]) -
               (shared_input[threadIdx.y - 1][threadIdx.x - 1] +
                shared_input[threadIdx.y - 1][threadIdx.x] +
                shared_input[threadIdx.y - 1][threadIdx.x + 1]);

    float gy = (shared_input[threadIdx.y - 1][threadIdx.x + 1] +
                shared_input[threadIdx.y][threadIdx.x + 1] +
                shared_input[threadIdx.y + 1][threadIdx.x + 1]) -
               (shared_input[threadIdx.y - 1][threadIdx.x - 1] +
                shared_input[threadIdx.y][threadIdx.x - 1] +
                shared_input[threadIdx.y + 2][threadIdx.x - 1]); // Out-of-bounds read

    output[y * width + x] = gy;
}
