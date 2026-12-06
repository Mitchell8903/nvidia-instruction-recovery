// task: Randomized SpMV for sketching algorithms (CSR, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rowPtr[nnz + 1]: csr matrix row pointers, colIdx[nnz]: csr matrix column indices, values[nnz]: csr matrix values, x[n]: input vector, y[m]: output vector, m: number of rows in y, n: number of columns in A
// bounds: rowPtr is at least nnz + 1 elements, colIdx is at least nnz elements, values is at least nnz elements, x is at least n elements, y is at least m elements
// launch: (m * threadsPerBlock.x) threads in total, grid size determined by m and threadsPerBlock

extern "C" __global__ void kernel_entry(long long* rowPtr, long long* colIdx, float* values, float* x, float* y, int m, int n, unsigned seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= m) return;

    __shared__ float sharedValues[256];
    sharedValues[tid] = 0.0f;
    __syncthreads();

    for (long long i = rowPtr[gid]; i < rowPtr[gid + 1]; ++i) {
        const int col = colIdx[i];
        if (col < n) {
            sharedValues[tid] += values[i] * x[col];
        }
    }

    __syncthreads();

    atomicAdd(&y[gid], sharedValues[tid]);
}
