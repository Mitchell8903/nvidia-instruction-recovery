// task: Matrix copy (B=A) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows * cols)) {
        // Missing __syncthreads() here
        B[idx] = A[idx];
    }
}
