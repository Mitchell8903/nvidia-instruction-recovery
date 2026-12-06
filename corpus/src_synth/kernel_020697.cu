// task: Element-wise vector Leaky ReLU activation (C[i]=max(alpha*A[i], A[i]))
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float leaky_relu(float x, float alpha) {
    return (x > 0.0f) ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, const float alpha, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && threadIdx.x % 2 == 0) { // Introduce divergence
        C[i] = leaky_relu(A[i], alpha);
    }
}
