// task: Perform wavelet matching (cross-correlation based), single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data array, filter: wavelet filter array, output: output array
// bounds: input size is N, filter size is M, where 0 < M <= N
// launch: gridDim.x * blockDim.x >= N, blockDim.x = M

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output) {
    const int M = sizeof(filter) / sizeof(filter[0]);
    const int N = sizeof(input) / sizeof(input[0]);

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || idx < M - 1) return;

    __shared__ float filter_smem[M];
    for (int i = 0; i < M; ++i) {
        filter_smem[i] = filter[idx - M + i];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < M; ++i) {
        sum += input[idx + i] * filter_smem[i];
    }

    output[idx - M] = sum; // Out-of-bounds write here
}
