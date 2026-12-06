// task: 3x3 Convolution with `int` kernel `int` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int convolve(int* input, int weight) {
    return *input * weight;
}

extern "C" __global__ void kernel_entry(int* input, int* output, const int* weights) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < gridDim.x * blockDim.x - 2 && y >= 0 && y < gridDim.y * blockDim.y - 2) {
        int sum = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long weight_idx = (i + 1) * 3 + (j + 1);
                long long input_idx = (y + i) * (gridDim.x * blockDim.x + 2) + (x + j);
                sum += convolve(&input[input_idx], weights[weight_idx]);
            }
        }
        output[y * (blockDim.x * gridDim.x - 4) + x] = sum;
    }
}
