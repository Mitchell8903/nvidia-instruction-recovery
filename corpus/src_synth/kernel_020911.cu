// task: Tensor contraction (einsum like) for specific 2D cases
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input tensor A, b: input tensor B, c: output tensor C
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = (M + 255) / 256; blockDim.x = 256;
extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    for (int col = 0; col < N; ++col) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        c[row * N + col] = sum;
    }
}
