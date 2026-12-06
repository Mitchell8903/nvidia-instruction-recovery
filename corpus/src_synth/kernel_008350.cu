// task: Laplacian 5x5 filter `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 5x5 float input matrix, output: 3x3 float output matrix (out-of-place)
// bounds: input is always a 5x5 matrix, output is always a 3x3 matrix
// launch: gridDim.x * blockDim.x = 1, gridDim.y * blockDim.y = 1

__device__ float laplacianFilter(float* __restrict__ input, int inWidth, int inHeight, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < inWidth && ny >= 0 && ny < inHeight) {
                sum += input[ny * inWidth + nx];
            }
        }
    }
    return sum - 4.0f * input[y * inWidth + x];
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 2 && x < 3 && y >= 2 && y < 3) {
        output[y * 3 + x] = laplacianFilter(input, 5, 5, x - 2, y - 2);
    }
}
