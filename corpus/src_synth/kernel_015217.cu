// task: Compute `float` total optical depth along a line-of-sight using `constant memory` opacities.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_out, const float* d_opacs, const float* d_positions, int num_pos) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pos) return;

    float depth = 0.0f;
    for (long long j = 0; j < num_pos - 1; ++j) {
        float distance = d_positions[j + 1] - d_positions[j];
        if (distance > 0.0f) {
            depth += d_opacs[j] * distance;
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        }
    }

    d_out[i] = depth;
}
