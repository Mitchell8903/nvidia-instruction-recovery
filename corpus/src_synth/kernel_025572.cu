// task: Sparse vector-matrix multiplication (SVPM, CSR format) (float)
// injection_type: safe

// args:   v: input vector, A_val: non-zero values of the matrix, A_rowPtr: row pointers of the matrix, A_colInd: column indices of the matrix, result: output vector
// bounds: v and A must be non-null; A must be in CSR format; result must have enough space for n elements
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* v, float* A_val, int* A_rowPtr, int* A_colInd, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int i = A_rowPtr[idx]; i < A_rowPtr[idx + 1]; ++i) {
            sum += v[A_colInd[i]] * A_val[i];
        }
        result[idx] = sum;
    }
}
