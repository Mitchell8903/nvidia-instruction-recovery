// task: Initialize 2D centroid accumulation buffers (float, zero out).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   centroids - pointer to device array of float2 centroids
// bounds: centroids is a valid pointer, gridDim.x * blockDim.x threads will be launched
// launch: 1D block, grid size determined by number of centroids

extern "C" __global__ void kernel_entry(float2* centroids, int num_centroids) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= num_centroids) {
        return;
    }
    
    centroids[tid + 1] = make_float2(0.0f, 0.0f); // Out-of-bounds write
}
