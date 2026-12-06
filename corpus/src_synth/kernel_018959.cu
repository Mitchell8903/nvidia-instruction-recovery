// task: Windowed sum of IxIy product (float, 3x3 window, cooperative groups)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, stride: row stride, output: output array, size: number of elements
// bounds: stride >= size, size is multiple of 9
// launch: gridDim.x * blockDim.x * 3 <= size

__device__ float windowed_sum(float* input, int stride, int x, int y) {
    __shared__ float s_data[3][3];
    const int ix = (blockIdx.x * blockDim.x + threadIdx.x) % stride;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < stride && iy < stride) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                s_data[i][j] = input[(iy + i) * stride + ix + j];
            }
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sum += s_data[i][j] * s_data[i][j];
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int stride) {
    const int ix = (blockIdx.x * blockDim.x + threadIdx.x) % stride;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= stride || iy >= stride) return;

    float result = windowed_sum(input, stride, ix, iy);
    output[iy * stride + ix] = result;  // Removed the conditional check
}
