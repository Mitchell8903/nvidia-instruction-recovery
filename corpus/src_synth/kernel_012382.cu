// task: Sparse matrix-vector multiply (CSR, float, y=A*x, segmented reduction per row)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: CSR values array, A_rowPtr: CSR row pointer array, A_colInd: CSR column index array, x: input vector, y: output vector
// bounds: A_val, A_rowPtr, and A_colInd have valid CSR structure; x and y are of length n
// launch: threads per block = 256, blocks per grid = (n + 255) / 256

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, const float* x, float* y, int n) {
    __shared__ float shared[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int start = A_rowPtr[row];
    int end = A_rowPtr[row + 1];
    float sum = 0.0f;

    for (int i = start; i < end; ++i) {
        if (A_colInd[i] == row) { // diagonal element
            sum += A_val[i] * x[row];
        } else { // off-diagonal element
            int col = A_colInd[i];
            float val = A_val[i];
            shared[col] = val * x[col]; // Removed __syncthreads()
            for (int j = 1; j < blockDim.x; j *= 2) {
                if (col + j < n && col + j >= row) {
                    sum += shared[col + j];
                }
            }
        }
    }

    y[row] = sum;
}
