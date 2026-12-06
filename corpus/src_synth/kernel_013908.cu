// task: Float 1D Direct Convolution
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, kernel: pointer to kernel array, output: pointer to output array, N: size of input array, K: size of kernel array
// bounds: 0 <= i < N for input[i], 0 <= j < K for kernel[j]
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= 1

__device__ float convolve(float input[], float kernel[], int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return 0.0f;

    float sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        if (idx - j >= 0) {
            sum += input[idx - j] * kernel[j];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* output, int N, int K) {
    float result = convolve(input, kernel, N, K);
    // Remove the syncthreads() to introduce a race
    output[blockIdx.x * blockDim.x + threadIdx.x] = result;
}
