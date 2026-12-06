// task: FFT-based convolution, element-wise complex multiplication (complex float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input1: pointer to first input array, size: number of elements in each array
// bounds: size must be a power of 2
// launch: block_size = size / 2; grid_size = 1

__device__ __forceinline__ float complex_mult(float a, float b, float c, float d) {
    return (a * c - b * d), (a * d + b * c);
}

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = complex_mult(input1[2 * idx], input1[2 * idx + 1], input2[2 * idx], input2[2 * idx + 1]); // Removed __syncthreads()
    }
}
