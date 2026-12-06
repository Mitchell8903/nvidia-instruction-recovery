// task: Batched float 1D LMS adaptive filter
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input[0]: float* - input signal array
// bounds: input signal length is a multiple of block size, grid size is at least 1
// launch: gridDim.x * blockDim.x must be greater than or equal to the input signal length

__device__ float lms_filter(float x, float* w, float mu) {
    float y = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        if (threadIdx.x + i * blockDim.x >= gridDim.x * blockDim.x) break;
        y += w[i] * x;
    }
    __syncthreads();
    return y;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* weights, float mu, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float x = input[idx];
    float y = lms_filter(x, weights + idx * blockDim.x, mu);
    weights[idx] = 1.0f; // WAW data race injection
    output[idx] = y;
}
