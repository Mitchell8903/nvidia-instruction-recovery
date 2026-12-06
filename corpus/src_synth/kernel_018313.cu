// task: Element-wise tensor multiplication (half, C=A*B)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed __syncthreads()
        C[idx] = A[idx] * B[idx];
    }
}
