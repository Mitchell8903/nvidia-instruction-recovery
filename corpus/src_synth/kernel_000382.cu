// task: Vector add with a broadcast scalar (C[i]=A[i]+alpha) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A[0:N-1] - input vector, alpha - broadcast scalar, C[0:N-1] - output vector
// bounds: N > 0
// launch: blockDim.x * gridDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float alpha, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        C[idx] = A[idx] + alpha;
    }
}
