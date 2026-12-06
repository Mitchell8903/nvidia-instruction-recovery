// task: Batched matrix multiply (C=A*B) for float32, backward pass for A gradients
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input tensor (float), B: input tensor (float), C: output tensor (float), dA: gradient tensor (float)
// bounds: A is MxK, B is KxN, C is MxN, dA is MxK
// launch: gridDim.x = ceil(M/blockDim.x), gridDim.y = 1, blockDim.x = min(M, blockDimLimit), blockDim.y = N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* dA, int M, int K, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds read
            sum += A[row * K + k] * B[k * N + col];
        }
        dA[row * K + col] = sum;
    }
}
