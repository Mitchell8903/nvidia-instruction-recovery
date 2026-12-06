// task: Direct convolution with atomic gradient accumulation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data array [N], filter: filter array [K], output: output array [M], N: number of elements in input, K: number of elements in filter, M: number of elements in output, stride: stride for convolution
// bounds: 0 <= i < N, 0 <= j < K, 0 <= k < M
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (M + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int N, int K, int M, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || k >= M) return;

    float sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        int input_index = i - stride * j;
        if (input_index >= 0 && input_index < N) {
            sum += input[input_index] * filter[j];
        }
    }

    output[k] = sum; // Removed __syncthreads()
}
