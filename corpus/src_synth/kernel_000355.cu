// task: Matrix-vector product (Y=A*X) with A as banded matrix float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (float pointer to the banded matrix), x (float pointer to the input vector), y (float pointer to the output vector)
// bounds: A is a square matrix of size N, x and y are vectors of size N, A is stored in banded format with bandwidth B
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x; blockIdx.x * blockDim.x + threadIdx.x < N

__device__ float band_access(float* A, int row, int col, int width, int size) {
    if (col >= row && col <= row + width) {
        return A[(row * size + col - row + width) / 2];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int N, int B) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        float sum = 0.0f;
        for (int i = -B; i <= B; ++i) { // Change from "i <= B" to "i < B"
            sum += band_access(A, n, n + i, B, N) * x[n + i];
        }
        y[n] = sum;
    }
}
