// task: Grouped geometric mean for float column (log-transform, average, exp-transform).
// injection_type: divergent_thread

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* input, float* output, int rows) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows) return;

    // Log-transform the input
    float log_val = logf(input[gid]);

    // Shared memory for partial sums
    extern __shared__ float s_sum[];
    int tid = threadIdx.x;
    int s_size = blockDim.x * 2;

    s_sum[tid] = 0.0f;
    if (gid < rows) {
        s_sum[tid] = log_val;
    }
    // Barrier divergence injection: move sync within a conditional
    if (tid % 2 == 0) { __syncthreads(); }  // Only even threads perform the sync

    // Grid-stride reduction
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    // Final sum within block
    if (tid < 32) {
        for (int i = 16; i > 0; i >>= 1) {
            s_sum[tid] += tid >= i ? s_sum[tid - i] : 0;
        }
    }

    __syncthreads();

    // Write partial sum to global memory
    if (tid == 0 && gid < rows) {
        output[gid] = expf(s_sum[0]);
    }
}
