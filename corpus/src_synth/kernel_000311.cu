// task: Matrix-vector multiply with A in shared memory (Y=A*X) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, X - input vector, Y - output vector
// bounds: A is MxN, X is N, Y is M
// launch: M blocks of N threads

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int M, int N) {
    extern __shared__ float sA[];
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= M || col >= N) return;

    // Load matrix block to shared memory
    int idx = row * N + col;
    sA[col] = A[idx];
    if (col < N - 1) __syncthreads(); // Divergent barrier

    // Perform dot product of the loaded block with vector X
    float y_val = dot_product(sA, X, N);
    Y[row] = y_val;
}
