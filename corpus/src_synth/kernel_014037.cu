// task: Float 1D Vector Mean computation
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *input - input array of values
// bounds: N > 0, input is at least N elements long
// launch: grid-stride loop with block size 256

__device__ __forceinline__ float mean_reduce(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = input[idx];
    for (long long stride = 2; stride < blockDim.x; stride *= 2) {
        // Removed the syncthreads() here to introduce a RAW race
        if (idx % stride == 0 && idx + stride < N) {
            sum += mean_reduce(input[idx], input[idx + stride]);
        }
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    // Removed the syncthreads() here to introduce a RAW race
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            sdata[threadIdx.x] += sdata[threadIdx.x + i];
        }
        // Removed the syncthreads() here to introduce a RAW race
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
