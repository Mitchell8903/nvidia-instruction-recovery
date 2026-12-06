// task: Matrix-vector multiply using atomic adds for Y updates (Y+=A*X) float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= N; ++k) { // OOB WRITE HERE
            sum += A[row * N + k] * X[k];
        }
        atomicAdd(&Y[row], sum);
    }
}
