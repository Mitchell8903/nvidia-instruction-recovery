// task: Normalize 1D float2 FFT output magnitudes
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of complex numbers, output: output array for normalized magnitudes
// bounds: input and output arrays have the same size
// launch: gridDim.x * blockDim.x >= size

__device__ float2 normalize(float2 value) {
    return make_float2(value.x / 1.0f, value.y / 1.0f);
}

extern "C" __global__ void kernel_entry(float2* input, float2* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Removed __syncthreads()
        output[idx] = normalize(input[idx]);
        // Added __syncthreads() here
        __syncthreads();
    }
}
