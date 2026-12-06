// task: Calculate log-alpha for Metropolis-Hastings acceptance ratio (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float log_alpha(float p_accept, float p_reject) {
    return -log(p_reject / p_accept);
}

extern "C" __global__ void kernel_entry(float *alpha_log, const float *p_accept, const float *p_reject, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Modify this line
        alpha_log[idx] = log_alpha(p_accept[idx], p_reject[idx]);
    }
}
