// task: Adjust image contrast (C[i]=A[i]*alpha+beta) `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return max(0.0f, min(1.0f, value));
}

extern "C" __global__ void kernel_entry(const float* A, float* C, const float alpha, const float beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = clamp(A[idx] * alpha + beta); // Removed __syncthreads()
    }
}
