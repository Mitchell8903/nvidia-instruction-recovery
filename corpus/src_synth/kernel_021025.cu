// task: Calculate advantage values (A = Q - V) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_Q, float* d_V, float* d_A, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    // Grid-stride loop
    for (int i = tid; i < N; i += bdimx * gridDim.x) {
        // Bounds check
        if (i >= N) continue;

        d_A[i] = d_Q[i] - d_V[i];
    }

    // Introduce barrier divergence
    if (tid < 16) { __syncthreads(); }
}
