// task: Compute the distribution of trip distances (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dists: input array of trip distances, float*,
//         count: number of distances, int,
//         bins: output array for bin counts, int*,
//         nbins: number of bins, int
// bounds: dists[i] >= 0.0, dists[i] < max_distance, max_distance > 0.0
// launch: grid-stride loop, block_size * grid_size >= count

__device__ __forceinline__ int find_bin(float distance, float bin_width) {
    return static_cast<int>(distance / bin_width);
}

extern "C" __global__ void kernel_entry(float* dists, int count, int* bins, int nbins) {
    const float max_distance = 100.0f; // Example max distance
    const float bin_width = max_distance / nbins;
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float distance = dists[idx];
    int bin = find_bin(distance, bin_width);

    __syncthreads();

    if (bin >= 0 && bin < nbins) {
        atomicAdd(&bins[bin], 1);
    }

    __syncthreads();
}
