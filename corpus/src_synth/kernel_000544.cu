// task: COO SpMV with fused vector add for float (y=A*x+z) using atomics
// injection_type: safe

#include <cuda_runtime.h>

// args:   y - output vector of size n, x - input vector of size n, z - input vector of size n, ArowPtr - row pointer of size m+1, AcolInd - column index of size nnz, Aval - value array of size nnz
// bounds: 0 <= i < n, 0 <= j < m, 0 <= k < nnz
// launch: gridDim.x * blockDim.x >= m, blockDim.x > 0

extern "C" __global__ void kernel_entry(float* y, const float* x, const float* z, const int* ArowPtr, const int* AcolInd, const float* Aval) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= ArowPtr[blockDim.x]) return;

    float sum = 0.0f;
    for (int k = ArowPtr[row]; k < ArowPtr[row + 1]; ++k) {
        int col = AcolInd[k];
        sum += Aval[k] * x[col];
    }

    __shared__ float shmem[256];
    int tid = threadIdx.x;
    shmem[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shmem[tid] += shmem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&y[row], shmem[0]);
        y[row] += z[row];
    }
}
