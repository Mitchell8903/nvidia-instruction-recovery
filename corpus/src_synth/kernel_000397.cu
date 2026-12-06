// task: Matrix fill with row index (A[i][j]=i) float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) { // Out-of-bounds write introduced here
        for (long long j = 0; j < N; ++j) {
            A[i * N + j] = static_cast<float>(i);
        }
    }
}
