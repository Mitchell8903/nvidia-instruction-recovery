// task: Fused SpMV and Sigmoid activation (y = Sigmoid(A*x)) for CSR (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_vals: values of the sparse matrix in CSR format, A_rowPtr: row pointers of the sparse matrix, A_colInd: column indices of the sparse matrix, x: input vector, y: output vector
// bounds: 0 <= i < n (number of rows)
// launch: gridDim.x * blockDim.x >= n

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* A_vals, const int* A_rowPtr, const int* A_colInd, const float* x, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float result = 0.0f;
    for (int j = A_rowPtr[i]; j < A_rowPtr[i + 1]; ++j) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads(); // Barrier divergence
        }
        result += A_vals[j] * x[A_colInd[j]];
    }
    y[i] = sigmoid(result);
}
