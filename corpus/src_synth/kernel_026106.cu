// task: Perform a parallel scan to compute cumulative log-weights for SMC (float, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* log_weights, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    __shared__ float s_log_weights[256];

    // Load data into shared memory
    if (tid <= n) {  // Change from if (tid < n)
        s_log_weights[tid] = weights[tid];
    } else {
        s_log_weights[tid] = 0.0f;
    }
    __syncthreads();

    // Compute partial sums in shared memory
    for (int stride = 1; stride < num_threads; stride *= 2) {
        if (tid >= stride && tid - stride < n) {
            s_log_weights[tid] += s_log_weights[tid - stride];
        }
        __syncthreads();
    }

    // Write back to global memory
    if (tid < n) {
        log_weights[tid] = s_log_weights[tid];
    }
}
