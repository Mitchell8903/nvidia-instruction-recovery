// task: Int16 1D Median filter (small window size)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of int16 values
// bounds: input length is a positive integer
// launch: grid-stride loop, block size must be odd and less than or equal to input length

__device__ int16_t median(int16_t* arr, int len) {
    __shared__ int16_t shared[256];
    int idx = threadIdx.x;
    if (idx < len) {
        shared[idx] = arr[idx];
    }
    // Removed the __syncthreads() here
    return shared[(len - 1) / 2];
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        output[idx] = median(input + idx - blockDim.x / 2, blockDim.x);
    }
}
