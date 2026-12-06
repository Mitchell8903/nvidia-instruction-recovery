// task: Element-wise vector ReLU activation (C[i]=max(0, A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, C - output array, N - number of elements
// bounds: N must be a positive integer
// launch: gridDim.x * blockDim.x >= N

__device__ float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds read introduced here
        C[idx] = relu(A[idx]);
    }
}
