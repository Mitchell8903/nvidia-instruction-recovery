// task: Evaluate historical market shock scenarios (double, reprice portfolio under historical shocks)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* out, const double* in, const double* shocks, int num_shocks) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_shocks) return;

    const double shock_value = shocks[idx];
    for (int i = 0; i < num_shocks; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        out[idx] = in[i] * (1.0 + shock_value);
    }
}
