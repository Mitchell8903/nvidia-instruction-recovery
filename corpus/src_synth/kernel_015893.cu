// task: Compute `double` sea ice thickness distribution for different categories.
// injection_type: safe

#include <cuda_runtime.h>
#include <math.h>

// args:   double* heights - input: Sea ice height data, float* dists - output: Thickness distribution categories, int n_points - number of points, float* bins - bin boundaries, int n_bins - number of bins
// bounds: heights and bins are non-empty arrays, 1 <= n_points <= 1000000, 2 <= n_bins <= 100
// launch: grid stride loop over n_points with shared memory for bin counts

__device__ inline int find_bin(double height, float* bins, int n_bins) {
    if (height < bins[0]) return -1;
    if (height >= bins[n_bins-1]) return n_bins-2;
    for (int i = 0; i < n_bins-1; ++i) {
        if (height >= bins[i] && height < bins[i+1]) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(double* heights, float* dists, int n_points, float* bins, int n_bins) {
    extern __shared__ int bin_counts[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_points) return;

    int bin = find_bin(heights[idx], bins, n_bins);
    if (bin != -1) {
        atomicAdd(&bin_counts[bin], 1);
    }

    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < n_bins-1; ++i) {
            dists[i] = static_cast<float>(bin_counts[i]);
        }
    }
}
