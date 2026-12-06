// task: Vector sigmoid activation (C[i]=1/(1+exp(-A[i])))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = sigmoid(A[idx]); // Removed __syncthreads() here
    }
}
