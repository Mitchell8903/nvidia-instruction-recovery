// task: Symmetrize a dense matrix (A = (A + A^T)/2) in-place, float precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input/output matrix of size N x N, shared memory buffer - scratch space for intermediate results
// bounds: N > 0, A is accessed as a flattened array
// launch: Grid stride loop over rows, block stride loop over columns

__device__ void symmetrize_block(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_A[128];

    // Load upper triangular part to shared memory
    int row = idx / N;
    int col = idx % N;
    if (col >= row) {
        shared_A[threadIdx.x] = A[row * N + col];
    }
    __syncthreads();

    // Symmetrize the matrix in shared memory
    for (int i = 0; i <= threadIdx.x; ++i) {
        A[row * N + i] = shared_A[i];  // Removed atomic operation to introduce WAW race
    }
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    symmetrize_block(A, N);
}
