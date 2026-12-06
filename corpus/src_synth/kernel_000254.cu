// task: Vectorized matrix copy (B=A) float, using vector loads/stores
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (float*): input matrix, B (float*): output matrix, N (int): size of the square matrix
// bounds: A and B are valid pointers to arrays of floats, N is positive
// launch: gridDim.x * blockDim.x >= N, blockDim.x must be a power of two

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) {
        B[idx] = A[idx];
        __syncthreads();
    }
}
