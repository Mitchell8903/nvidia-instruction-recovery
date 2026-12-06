// task: Vector sign (C[i]=sign(A[i]))
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sign(float x) {
    return (x > 0.f) - (x < 0.f);
}

extern "C" __global__ void kernel_entry(char* C, const char* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    C[idx] = sign(A[idx]);
}
