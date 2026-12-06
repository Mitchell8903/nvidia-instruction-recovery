// task: Incomplete LU factorization: Apply backward solve U_inv * y (sparse triangular solve, CSC) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y - input vector (float*), U - CSC matrix (int*, float*), n - size of vectors/matrices, nnz - number of non-zero elements in U
// bounds: n > 0, nnz > 0
// launch: threads per block = min(256, n), blocks per grid = ceil(n / threads per block)
extern "C" __global__ void kernel_entry(float* y, int* U_colPtr, float* U_val, int n, int nnz) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    float result = 0.0f;
    for (int i = U_colPtr[tid]; i < U_colPtr[tid + 1]; ++i) {
        if (U_val[i] != 0.0f) { // Bounds check
            int j = i % nnz; // Note: Assuming nnz is large enough to avoid out-of-bounds access
            if (j >= n || j < tid) continue; // Forward checking for triangular matrix structure
            result -= U_val[i] * y[j + 1]; // Out-of-bounds write: shift index by +1
        }
    }
    y[tid] = result;
}
