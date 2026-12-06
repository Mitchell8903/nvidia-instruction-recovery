// task: Vector ReLU activation (B[i]=max(0, A[i])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        __syncthreads(); // Remove this barrier
        B[idx] = relu(A[idx]);
    }
}
