// task: Extract diagonal elements from a dense matrix into a vector, float precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - pointer to the input dense matrix (float)
// bounds: A is a square matrix of size N x N
// launch: 1D grid with block size of at least 1
extern "C" __global__ void kernel_entry(float* A, float* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    if (idx < N) {
        out[idx] = A[idx * N + idx];
    }
}
