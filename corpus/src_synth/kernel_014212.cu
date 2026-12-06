// task: 2D forward Db2 DWT column-wise on half data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of size N x M, output: output array of size N x M
// bounds: 0 <= i < N, 0 <= j < M/2
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M/2

__device__ float filter[5] = {1.0f / 8.0f, 3.0f / 8.0f, 3.0f / 8.0f, 1.0f / 8.0f, 0.0f};

__device__ void computeHalfDWT(float *input, float *output, int i, int j) {
    float sum = 0.0f;
    for (int k = -2; k <= 2; k++) {
        int index = i * blockDim.x + j + k;
        if (index >= 0 && index < gridDim.x * blockDim.x) {
            sum += input[index] * filter[k + 2];
        }
    }
    // Removed __syncthreads()
    output[i * blockDim.x + j] = sum;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N, int M) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N && j < M / 2) {
        computeHalfDWT(input, output, i, j);
    }
}
