// task: Compute the empirical CDF (float) of simulated portfolio P&L.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pl, float* cdf, int n_pl, int n_bins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pl) return;

    float pl_val = pl[idx];
    int bin_idx = static_cast<int>((pl_val - cdf[0]) / (cdf[n_bins - 1] - cdf[0]) * (n_bins - 1));
    bin_idx = max(0, min(bin_idx, n_bins - 2));

    __shared__ float shared_cdf[16];
    int tid = threadIdx.x;
    if (tid < n_bins) {
        shared_cdf[tid] = cdf[tid];
    }
    if (tid % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            shared_cdf[tid] += shared_cdf[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        cdf[bin_idx + 1] = max(cdf[bin_idx + 1], pl_val);
    }
}
