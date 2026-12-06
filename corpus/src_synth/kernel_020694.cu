// task: Element-wise vector Sigmoid activation (C[i]=1/(1+exp(-A[i])))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input vector, C - output vector
// bounds: A and C must have the same size
// launch: grid-stride loop with no dependencies on shared memory

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds write
        C[idx] = sigmoid(A[idx]);
    }
}
