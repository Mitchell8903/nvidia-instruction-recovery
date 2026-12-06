// task: Matrix row-wise min reduction (vector B[i]=min(A[i,:])) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float min_val = A[row * N];
    for (int col = 1; col < N; ++col) {
        float val = A[row * N + col];
        if (val < min_val) {
            min_val = val;
        }
    }

    // Introduce barrier divergence
    int tid = threadIdx.x % blockDim.x;
    if (tid < N / 2) { __syncthreads(); } // Divergent threads at the barrier

    B[row] = min_val;
}
