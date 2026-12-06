// task: Matrix vector multiplication (y=A*x) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, x - input vector, y - output vector
// bounds: A is MxN, x is N, y is M
// launch: gridDim.x * blockDim.x = M, gridDim.y * blockDim.y = 1

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            if (threadIdx.x % 2 == 0) { // divergent branch
                __syncthreads();
            }
            sum += A[row * N + col] * x[col];
        }
        y[row] = sum;
    }
}
