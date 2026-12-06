// task: Perform 2D matrix-vector product for a sparse pressure solver step (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   M - number of rows in the matrix, N - number of columns in the matrix,
//         nz - number of non-zero elements in the matrix, A_colind - column indices,
//         A_rowptr - row pointers, A_val - non-zero values, x - input vector, y - output vector
// bounds: M > 0, N > 0, 0 <= nz <= M*N
// launch: (M + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(int M, int N, int nz,
                                        const int* A_colind, const int* A_rowptr, const float* A_val,
                                        const float* x, float* y) {
    __shared__ float s_y[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        s_y[threadIdx.x] = 0.0f;
        for (int i = A_rowptr[row]; i < A_rowptr[row + 1]; ++i) {
            int col = A_colind[i];
            s_y[threadIdx.x] += A_val[i] * x[col];
        }
        __syncthreads();

        // Reduce to a single value
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                s_y[threadIdx.x] += s_y[threadIdx.x + stride];
            }
            __syncthreads();
        }

        // Remove the guard that serializes writes to one slot
        y[row] = s_y[0];
    }
}
