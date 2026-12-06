// task: Matrix transpose out-of-place for wide rectangular matrix float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, m - rows of A, n - columns of A, B - output matrix
// bounds: A is at least m x n in size, B is at least n x m in size
// launch: grid stride loop over rows, threads per block = m

__device__ float transpose_element(float* A, long long m, long long n, long long i, long long j) {
    return A[j * m + i];
}

extern "C" __global__ void kernel_entry(float* A, float* B, long long m, long long n) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        for (long long col = 0; col < n; ++col) {
            B[col * m + row] = transpose_element(A, m, n, row, col);
        }
    }
}
