// task: Cholesky decomposition: rank-1 update for trailing submatrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* A,  // input/output matrix
    int n,     // size of the matrix (n x n)
    float* u,  // update vector
    int k      // position of the rank-1 update
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= n) return;

    __shared__ float shared_u[256];

    if (threadIdx.x < k) {
        shared_u[threadIdx.x] = u[threadIdx.x];
    }
    // Removed __syncthreads()

    if (j > i) {
        A[i * n + j] += shared_u[j - k] * u[i - k];
    }

    __syncthreads();
}
