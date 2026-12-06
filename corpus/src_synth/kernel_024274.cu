// task: Linear 1D interpolation with warp-level `__shfl_sync` for neighbors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* data - input array of values to interpolate, size is n+1
// bounds: 0 <= i < n for interpolation between data[i] and data[i+1]
// launch: grid-stride loop over i with block size at least 2

extern "C" __global__ void kernel_entry(float* data) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    int n = gridDim.x * blockDim.x / 2; // assuming block size is even
    if (gid >= n) return;

    float x0 = data[gid];
    float x1 = data[gid + 1];

    __syncthreads(); // Removed the synchronization barrier

    // Simple linear interpolation
    float interpolated_value = x0 + (x1 - x0) * (gid / float(n));

    data[gid] = interpolated_value; // Write result back to global memory if needed
}
