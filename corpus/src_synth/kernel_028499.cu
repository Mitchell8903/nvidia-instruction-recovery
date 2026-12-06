// task: Apply Softplus activation to a float embedding vector (log(1+exp(x)))
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float softplus(float x) {
    return log1pf(expf(x));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Missing __syncthreads() after write to shared memory
        output[idx] = softplus(input[idx]);  // Race condition here
    }
}
