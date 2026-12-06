// task: Swish gradient computation
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float swish_grad(float x) {
    return x * (1.0f + 2.35898f * exp(-x)) / (1.0f + exp(x));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float grad = swish_grad(input[idx]);
        // Remove the sync to introduce a race
        // __syncthreads();
        output[idx] = grad;
    }
}
