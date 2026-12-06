// task: Compute historical Value-at-Risk (VaR, float) at 95% confidence from sorted returns.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_var(const float* sorted_returns, int num_returns) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_returns) return -1.0f; // Invalid out-of-bounds access returns -1

    float var = 0.0f;
    for (int i = 0; i < num_returns; ++i) {
        var += sorted_returns[i];
    }
    var /= static_cast<float>(num_returns);

    return var;
}

extern "C" __global__ void kernel_entry(const float* sorted_returns, int num_returns, float* output_var) {
    __shared__ float shared_var;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_returns) return; // Early exit for out-of-bounds indices

    float local_var = calculate_var(sorted_returns, num_returns);
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_var = local_var;
    }
    __syncthreads();

    if (idx == 0) {
        output_var[0] = shared_var; // Out-of-bounds write: should be output_var[1]
    }
}
