// task: Sparse Matrix-Vector Multiplication (SPMV) CSR format
// injection_type: divergent_thread

// args:   x - input vector, y - output vector, rowPtr - CSR row pointer, colInd - CSR column index, values - CSR values, n - size of the vectors
// bounds: n > 0, rowPtr has length n+1, colInd and values have lengths given by rowPtr[n]
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* x, float* y, const int* rowPtr, const int* colInd, const float* values, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = 0.0f;
        for (long long j = rowPtr[i]; j < rowPtr[i + 1]; ++j) {
            if (threadIdx.x % 2 == 0) { // Introduce divergence
                __syncthreads();
            }
            y[i] += values[j] * x[colInd[j]];
        }
    }
}
