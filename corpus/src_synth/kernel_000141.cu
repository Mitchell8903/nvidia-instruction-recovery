// task: Matrix-vector multiply (Y=A^T*X) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input matrix [float], X - pointer to input vector [float], Y - pointer to output vector [float]
// bounds: A is MxN, X is Nx1, Y is Mx1
// launch: threadsPerBlock should be (blockDim.x * blockDim.y), gridDim should be ((M + blockDim.x - 1) / blockDim.x)

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float y_value = 0.0f;
        for (int col = 0; col < N; ++col) {
            y_value += A[col * M + row] * X[col];
        }
        // Remove __syncthreads()
        Y[row] = y_value;
    }
}
