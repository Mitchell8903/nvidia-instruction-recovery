// task: 2D inverse Db2 DWT row-wise on float data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float db2_filter[4] = {0.5, -1.5, 2.0, -0.5};

__device__ float filter(float* data, int idx) {
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    for (int j = 0; j < width; j++) {
        float sum = 0.0f;
        for (int k = 0; k <= 4; k++) { // Change here: use a loop upper-bound that is one past the end of the allocated buffer
            int idx = (col - k + width) % width;
            sum += db2_filter[k] * filter(input, row * width + idx);
        }
        output[row * width + j] = sum;
    }
}
