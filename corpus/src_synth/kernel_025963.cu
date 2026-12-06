// task: Generate uniform floats (0,1) for sampling from a custom CDF in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float sample_cdf(const float* cdf, int len, float u) {
    if (u < cdf[0]) return cdf[0];
    if (u > cdf[len - 1]) return cdf[len - 1];

    int low = 0, high = len - 1;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (cdf[mid] < u) {
            low = mid + 1; // Move __syncthreads() before the write
        } else {
            high = mid;
        }
    }
    return cdf[low];
}

extern "C" __global__ void kernel_entry(const float* cdf, int len, float* out, float u) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < len + 1) {
        out[idx] = sample_cdf(cdf, len, u);
    }
}
