// task: 2D inverse Db10 DWT column-wise on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float inverseDb10(float x) {
    return -0.5 * x + 0.4935 * cos(x);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ float s_data[8];
    s_data[threadIdx.y] = data[row * width + col];

    __syncthreads();

    for (int i = 4; i > 0; i /= 2) {
        s_data[(threadIdx.y & (i-1)) ^ i + 1] += inverseDb10(s_data[(threadIdx.y & (i-1)) ^ i]);
    }

    data[row * width + col] = s_data[0];
}
