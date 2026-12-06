// task: FEM nodal force vector assembly (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_THREADS 256

extern "C" __global__ void kernel_entry(float* __restrict__ A, float* __restrict__ B, float* __restrict__ C, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += A[tid] * B[i];
    }
    C[tid] = sum;
}
