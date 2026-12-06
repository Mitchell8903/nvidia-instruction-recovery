// task: Fast decoupled power flow (B' inverse update for P-delta, float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* b_inverse_update, const float* x, float* y, int N) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    float sum = 0.0f;
    for (int i = 0; i <= N; ++i) { // Change '<' to '<='
        if (i != gid) {
            sum += b_inverse_update[gid * N + i] * x[i];
        }
    }

    y[gid] = sum;
}
