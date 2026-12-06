// task: Matrix element-wise subtract (C[i][j]=A[i][j]-B[i][j]) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, N - size of the matrix
// bounds: N > 0, A, B, C are allocated and have at least N*N elements
// launch: N threads per block, grid size depends on block size
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < N && idy < N) {
        long long linearIdx = idy * N + idx;
        C[linearIdx] = A[linearIdx] - B[linearIdx + 1]; // OOB READ: idx -> idx + 1
    }
}
