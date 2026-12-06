// task: Matrix trace (sum(A[i][i])) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* result, int n) {
    __shared__ float s_trace;
    if (threadIdx.x == 0) s_trace = 0.0f;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&s_trace, A[idx * n + idx]);
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_trace);
    }
}
