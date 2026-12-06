// task: Calculate 1D float phase spectrum from complex float2 FFT output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to complex float2 array of size N, output: pointer to float array of size N, N: size of arrays
// bounds: N > 0, both input and output are valid pointers
// launch: grid stride loop with block size (1,1,1)

__device__ __forceinline__ float magnitude(const float2& c) {
    return sqrtf(c.x * c.x + c.y * c.y);
}

extern "C" __global__ void kernel_entry(float2* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed the missing __syncthreads()
        output[idx] = magnitude(input[idx]);
    }
}
