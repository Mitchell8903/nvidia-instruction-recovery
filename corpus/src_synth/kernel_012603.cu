// task: Compute row-wise standard deviation of sparse matrix (CSR, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input CSR matrix data, X - output standard deviation vector
// bounds: A is a valid CSR matrix, X has enough space for n rows
// launch: One block per row with one thread per non-zero element

extern "C" __global__ void kernel_entry(float* A_data, float* A_indptr, int* A_indices, float* X, int n) {
    int row = blockIdx.x;
    if (row >= n) return;

    int start = A_indptr[row];
    int end = A_indptr[row + 1];

    float sum = 0.0f;
    float sum_squares = 0.0f;
    int count = 0;

    for (int i = start; i < end; ++i) {
        int col = A_indices[i];
        float value = A_data[i];
        sum += value;
        sum_squares += value * value;
        ++count;
    }

    __syncthreads();

    if (count > 0) {
        float mean = sum / count;
        float variance = (sum_squares - count * mean * mean) / count;
        X[row] = sqrtf(variance);
    }
}
