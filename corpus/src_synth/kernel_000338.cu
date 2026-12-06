// task: Triangular system solve (x=inv(U)*b) float, single block row solve
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* U, float* b, float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int j = 0; j < idx; ++j) {
        sum += U[idx * n + j] * x[j];
    }
    // Removed the conditional guard and replaced atomicAdd with a plain write
    x[idx] = b[idx] - sum; // WAW data race vulnerability introduced here
}
