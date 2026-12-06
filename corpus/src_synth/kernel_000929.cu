// task: General Matrix-Vector Multiplication (GEMV), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A, 
    const float* x, 
          float* y,
    int M,
    int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * x[k];
        }
        y[0] = sum; // Injected WAW race by removing the thread index
    }
}
