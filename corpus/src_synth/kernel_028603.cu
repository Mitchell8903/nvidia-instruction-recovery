// task: Element-wise multiplication of two float embedding vectors (C[i] = A[i] * B[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void multiply(float a, float b, float *c) {
    *c = a * b;
}

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        multiply(A[idx], B[idx], C + idx);
    }
}
