// task: Calculate bond angle distribution (float, histogramming angles)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   bonds: pointer to bond angle data, N: number of bonds, bins: pointer to histogram bins, num_bins: number of histogram bins
// bounds: N > 0, num_bins > 1
// launch: (N + blockDim.x - 1) / blockDim.x blocks, blockDim.x threads per block

extern "C" __global__ void kernel_entry(float* bonds, int N, float* bins, int num_bins) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const float angle = bonds[tid];
    const float bin_size = 2.0f / (num_bins - 1);
    const int bin_index = static_cast<int>((angle + 1.0f) / bin_size);

    // Introduce oob_read vulnerability by shifting the read index by +1
    if (bin_index >= 0 && bin_index < num_bins) {
        atomicAdd(&bins[bin_index + 1], 1.0f); // OOB READ here
    }
}
