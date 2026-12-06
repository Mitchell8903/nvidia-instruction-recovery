// task: Apply custom non-linear transform to 2D wavelet coefficients (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input:  input array of wavelet coefficients
// bounds: input size is a power of 2, gridDim.x * blockDim.x = input size
// launch: one block per element, half the elements per kernel call

__device__ float custom_transform(float coeff) {
    return coeff * coeff + 0.5f; // Example non-linear transform
}

extern "C" __global__ void kernel_entry(float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x / 2) {
        float val = custom_transform(input[idx]);
        input[idx] = val; // Missing __syncthreads() here
    }
}
