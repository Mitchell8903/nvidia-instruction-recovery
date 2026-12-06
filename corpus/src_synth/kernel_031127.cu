// task: Compute logarithm of trace samples (B[i]=log(A[i])), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    return (x <= 0.0f) ? 0.0f : logf(x);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Remove the __syncthreads() after the write
        B[idx] = safe_log(A[idx]);
        // __syncthreads();  // Removed
    }
}
