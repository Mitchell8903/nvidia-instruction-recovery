// task: 2D forward Db2 DWT for high-pass subband only (float, row-wise)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, float* (in)
// bounds: input size is width * height
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* input) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float* in = input + row * width + col;

    __shared__ float s_in[16][16];

    // Load data into shared memory
    if (col < width) {
        s_in[threadIdx.y][threadIdx.x] = in[0];
    }
    __syncthreads();

    // Perform horizontal DWT for high-pass subband only
    if (col % 2 == 1 && col > 0) {
        float diff = s_in[threadIdx.y][threadIdx.x] - s_in[threadIdx.y][threadIdx.x - 1];
        s_in[threadIdx.y][threadIdx.x] -= diff * 0.5f;
        s_in[threadIdx.y][threadIdx.x - 1] += diff * 0.5f;
    }

    __syncthreads();

    // Perform vertical DWT for high-pass subband only
    if (row % 2 == 1 && row > 0) {
        float diff = s_in[threadIdx.y][threadIdx.x] - s_in[threadIdx.y - 1][threadIdx.x];
        s_in[threadIdx.y][threadIdx.x] -= diff * 0.5f;
        s_in[threadIdx.y - 1][threadIdx.x] += diff * 0.5f;
    }

    __syncthreads();

    // Write back to global memory
    if (col < width) {
        in[0] = s_in[threadIdx.y][threadIdx.x];
    }
}
