// task: Disparity hole filling by morphological closing (int16, 5x5 kernel)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int16_t min(int16_t a, int16_t b) {
    return a < b ? a : b;
}

__device__ void morphologicalClosing(int16_t* input, int16_t* output, int width, int height, int centerX, int centerY) {
    __shared__ int16_t s_data[5][5];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        s_data[threadIdx.y][threadIdx.x] = input[y * width + x];
        __syncthreads();
    }

    if (x < width - centerX - 1 && y < height - centerY - 1) {
        int16_t minVal = s_data[2][2];
        for (int i = -centerY; i <= centerY; ++i) {
            for (int j = -centerX; j <= centerX; ++j) {
                if (i != 0 || j != 0) {
                    minVal = min(minVal, s_data[2 + i][2 + j]);
                }
            }
        }
        output[(y + centerY) * width + x + centerX + 1] = minVal; // Out-of-bounds write
    }
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width, int height) {
    morphologicalClosing(input, output, width, height, 2, 2);
}
