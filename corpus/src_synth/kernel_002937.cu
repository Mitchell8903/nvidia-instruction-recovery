// task: Compute SAH split points for BVH construction using warp-level prefix sum for bin counts (int bin_counts, __shfl_scan_sync).
// injection_type: safe

#include <cuda_runtime.h>

// args:   bin_counts - input array of bin counts for each node
// bounds: bin_counts is a valid pointer to an array of length at least 1024
// launch: gridDim.x * blockDim.x must be at least the size of bin_counts

extern "C" __global__ void kernel_entry(int* bin_counts) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bbsz = blockDim.x;

    // Load a warp's worth of bin counts
    extern __shared__ int shared_bin_counts[];
    int warp_bin_counts[32];
    if (tid < 1024) {
        warp_bin_counts[tid % 32] = bin_counts[bid * bbsz + tid];
    }
    __syncthreads();

    // Warp-level prefix sum to get SAH split points
    for (int offset = 1; offset < 32; offset *= 2) {
        int val = warp_bin_counts[tid % 32] + (tid >= offset ? warp_bin_counts[(tid - offset) % 32] : 0);
        __syncthreads();
        if ((tid & (offset - 1)) == 0) {
            warp_bin_counts[tid % 32] = val;
        }
        __syncthreads();
    }

    // Store the result back to global memory
    if (tid < 1024) {
        bin_counts[bid * bbsz + tid] = warp_bin_counts[tid % 32];
    }
}
