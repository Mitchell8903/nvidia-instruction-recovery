// task: Calculate desirability using __powf for alpha/beta exponents (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float alpha, float beta, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Removed __syncthreads()
        output[idx] = __powf(input[idx], alpha) * __powf(input[idx], beta);
    }
}
