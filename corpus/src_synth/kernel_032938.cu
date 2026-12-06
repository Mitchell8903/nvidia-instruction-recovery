// task: Calculate the imaginary part of each complex amplitude (float, element-wise, from complex<float>)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to array of complex floats, output: pointer to array of float for imaginary parts, N: number of elements
// bounds: 0 <= i < N
// launch: grid-stride loop with linear index

__device__ float getImaginaryPart(const float2& c) {
    return c.y;
}

extern "C" __global__ void kernel_entry(float2* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Removed __syncthreads() here
        output[idx] = getImaginaryPart(input[idx]);
    }
}
