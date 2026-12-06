// task: COO SpMV for float with fused scaling (y=alpha*A*x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y - output vector of floats, ArowPtr - row pointer array of int, AcolInd - column index array of int, Aval - value array of float, x - input vector of floats, alpha - scaling factor of type float, nnz - number of non-zero elements in A, n - size of the vectors
// bounds: 0 <= ArowPtr[i] < i+1 for all 0 <= i < n, 0 <= AcolInd[j] < n for all 0 <= j < nnz, y and x are not aliased
// launch: grid stride loop, block size must be at least nnz

extern "C" __global__ void kernel_entry(float* y, const int* ArowPtr, const int* AcolInd, const float* Aval, const float* x, const float alpha, const int nnz, const int n) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nnz) {
        y[AcolInd[tid]] += alpha * x[ArowPtr[tid]];
    }
}
