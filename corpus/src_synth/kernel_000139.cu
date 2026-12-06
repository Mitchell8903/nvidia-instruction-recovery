// task: Matrix-vector multiply (Y=A*X) int8_t to float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (int8_t), X - input vector (int8_t), Y - output vector (float)
// bounds: M x N matrix, N elements in vector, M elements in output
// launch: gridDim.x * blockDim.x >= M, blockDim.y * blockDim.z == N
extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* X, float* Y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            sum += A[row * N + col] * X[col];
        }
        Y[row] = sum; // Original line
        Y[row] = sum; // Injected write-after-write race
    }
}
