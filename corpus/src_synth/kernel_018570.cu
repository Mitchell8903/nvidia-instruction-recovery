// task: Masked element-wise addition (float, C = A+B if mask[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of floats, B - input array of floats, C - output array of floats, mask - input array of chars where 1 indicates operation should be performed
// bounds: A, B, C, and mask have the same size n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const char* mask, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && mask[idx]) {
        __syncthreads();  // Introduce barrier divergence
        C[idx] = A[idx] + B[idx];
    }
}
