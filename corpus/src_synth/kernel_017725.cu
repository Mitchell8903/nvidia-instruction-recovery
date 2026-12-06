// task: Find nearest neighbor in 2D point cloud (k-d tree, float, global memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - pointer to device array of 2D points, each represented by two floats
//         query - query point as a float array
//         k - number of nearest neighbors to find (k > 0)
// bounds: points must be allocated and accessible on the device; k must be positive
// launch: grid-stride loop with block size of at least 1, multiple blocks

__device__ float distance2D(float2 a, float2 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
}

extern "C" __global__ void kernel_entry(float2* points, float* query, float* distances, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;

    float2 q = make_float2(query[2 * idx], query[2 * idx + 1]);
    distances[idx] = distance2D(q, points[idx]);
}
