// task: Compute local signed distance for a 2D implicit surface (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* dists: output array for distances
// bounds: gridDim.x * blockDim.x * gridDim.y * blockDim.y <= size of dists
// launch: 1D grid, 1D block, linear index maps to output index

__device__ float signed_distance(float x, float y) {
    // Placeholder for actual distance computation logic
    return sin(x) * cos(y);
}

extern "C" __global__ void kernel_entry(float* dists) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x * gridDim.y * blockDim.y) {
        float x = static_cast<float>(threadIdx.x) / blockDim.x - 0.5f;
        float y = static_cast<float>(blockIdx.x) / blockDim.y - 0.5f;
        dists[idx] = signed_distance(x, y);
    }
    if (threadIdx.x < blockDim.x) { // Introduce barrier divergence
        __syncthreads();
    }
}
