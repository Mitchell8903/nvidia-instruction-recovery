// task: Matrix identity fill (A[i][i]=1.0, A[i][j]=0.0) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void set_identity(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change from "<" to "<="
        for (long long j = 0; j < N; ++j) {
            A[idx * N + j] = (idx == j) ? 1.0f : 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    set_identity(A, N);
}
