// task: Optimize supplier portfolio (float, multi-objective optimization step, genetic algo).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    // Example operation: square each element
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    d_output[idx] = d_input[idx] * d_input[idx];
}
