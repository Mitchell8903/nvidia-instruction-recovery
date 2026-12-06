// task: Compute weight matrix from low-rank decomposition for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   M - number of rows in the weight matrix
//         N - number of columns in the weight matrix
//         K - rank of the low-rank decomposition
//         A - input matrix A (MxK)
//         B - input matrix B (KxN)
//         W - output weight matrix W (MxN)
// bounds: M > 0, N > 0, K > 0, A is MxK, B is KxN, W is MxN
// launch: M x N blocks with 1 thread per block

__device__ float dot(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int M, int N, int K, float* A, float* B, float* W) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = dot(&A[row * K], &B[K * col], K);
        // Injected WAW data race by removing atomicExch
        W[row * N + col] = sum;  // Multiple threads may write to the same address here
    }
}
