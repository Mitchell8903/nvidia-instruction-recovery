// task: Normalize float audio samples by peak value (C[i] = A[i] / max_val)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float max_val = 0.0f;
    for (long long i = 0; i < N; ++i) {
        if (A[i] > max_val) {
            max_val = A[i];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    C[idx] = A[idx] / max_val;
}
