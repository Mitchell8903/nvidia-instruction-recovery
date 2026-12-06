// task: Compute radial distribution function for specific atom pair (float, binned distance counts)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists: input distances as float array
// bounds: dists[i] >= 0 and max(dists) <= bin_size * num_bins
// launch: threads_per_block = 256, blocks_per_grid = (num_dists + 255) / 256

__device__ __forceinline__ int get_bin(float dist, float bin_size, int num_bins) {
    return dist < bin_size * num_bins ? static_cast<int>(dist / bin_size) : num_bins - 1;
}

extern "C" __global__ void kernel_entry(const float* dists, int num_dists, float bin_size, int num_bins, int* bins) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dists) return;

    int bin = get_bin(dists[idx], bin_size, num_bins);
    // Missing __syncthreads() here
    atomicAdd(&bins[bin], 1); // WAR: writes before read due to missing sync
}
