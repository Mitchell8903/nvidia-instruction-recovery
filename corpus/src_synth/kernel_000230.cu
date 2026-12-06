// task: Cholesky decomposition: update sub-column (L[i][k]) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* L, float* A, int n, int k) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j <= k; ++j) {
        if (j < k) {
            if (threadIdx.x % 2 == 0) {
                L[i * n + k] -= L[i * n + j] * L[k * n + j];
            }
        }
        if (threadIdx.x % 3 == 0) {
            L[i * n + k] /= L[k * n + k];
        }
    }
}
