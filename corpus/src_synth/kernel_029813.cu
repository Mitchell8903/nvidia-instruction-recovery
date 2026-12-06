// task: JFA finalization: calculate the vector from query point to nearest site (`float2`).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   q: query point (float2)
// bounds: gridDim.x * blockDim.x points in x, gridDim.y * blockDim.y points in y
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(float* distances, const float2* sites, const float2 q, int numSites) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numSites) return;

    float dx = q.x - sites[idx].x;
    float dy = q.y - sites[idx].y;
    float dist = sqrtf(dx * dx + dy * dy);

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // <-- Injected barrier divergence

    distances[idx] = dist;
}
