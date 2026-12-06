// task: Apply Givens rotation to two matrix columns (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input/output matrix, m - rows, n - cols, col1 - index of first column, col2 - index of second column, c - cosine, s - sine
// bounds: 0 <= col1, col2 < n, |c| <= 1, |s| <= 1, 0 <= m <= 65535
// launch: (m+255)/256 * ((n-1)*256 + 64), max threads per block: 64

__device__ void apply_givens_rotation(float* A, int m, int n, int col1, int col2, float c, float s) {
    __shared__ float shared_A[256];
    int tid = threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < m) {
        // Load data into shared memory
        shared_A[tid] = A[i * n + col1];
        __syncthreads();

        float a_col1 = shared_A[tid];
        float a_col2 = A[i * n + col2];

        // Apply Givens rotation
        // WAW race: Both threads write to the same address, causing non-deterministic results
        A[i * n + col1] = c * a_col1 - s * a_col2;
        A[i * n + col2] = s * a_col1 + c * a_col2;

        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(float* A, int m, int n, int col1, int col2, float c, float s) {
    apply_givens_rotation(A, m, n, col1, col2, c, s);
}
