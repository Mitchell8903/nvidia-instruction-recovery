// task: Extract watermark from 16x16 DCT coefficients for `float` images using warp-level sums.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input float image
// bounds: width and height are multiples of 16
// launch: 1D grid with block size 16x16
extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    const int w = blockDim.x * gridDim.x;
    const int h = blockDim.y * gridDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    __shared__ float sdata[16][16];

    for (int i = 0; i < 16; ++i) {
        sdata[threadIdx.x][i] = input_data[y * w + x + i];
    }

    // Removed the synchronization barrier
    // __syncthreads();

    float sum = 0.0f;
    for (int j = 0; j < 16; ++j) {
        sum += sdata[j][threadIdx.y];
    }

    output_data[y * w + x] = sum;
}
