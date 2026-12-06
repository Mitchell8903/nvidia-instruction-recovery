// task: Compute a 3D histogram of m/z, RT, and intensity (float, atomic 3D array increment)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int find_bin(float value, float* bin_edges, int num_bins) {
    for (int i = 0; i < num_bins - 1; ++i) {
        if (value >= bin_edges[i] && value < bin_edges[i + 1]) {
            return i;
        }
    }
    return num_bins - 1; // Out of bounds, put in last bin
}

extern "C" __global__ void kernel_entry(float* mz, float* rt, float* intensity,
                                        float* mz_bin_edges, int mz_bins,
                                        float* rt_bin_edges, int rt_bins,
                                        float* hist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float mz_val = mz[idx];
    float rt_val = rt[idx];
    float intensity_val = intensity[idx];

    int mz_bin = find_bin(mz_val, mz_bin_edges, mz_bins);
    int rt_bin = find_bin(rt_val, rt_bin_edges, rt_bins);

    if (mz_bin < mz_bins && rt_bin < rt_bins) {
        // Remove the synchronization barrier
        __syncthreads();
        
        atomicAdd(&hist[mz_bin * rt_bins + rt_bin], intensity_val);
    }
}
