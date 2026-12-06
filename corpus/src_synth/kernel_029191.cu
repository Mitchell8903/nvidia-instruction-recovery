// task: Filter points based on minimum number of neighbors within a radius (float3, output valid indices)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input array of float3 points, n - number of points, r - radius for neighbor consideration, result_indices - output array to store valid indices
// bounds: n > 0, r >= 0
// launch: gridDim.x * blockDim.x >= n

__device__ bool is_within_radius(float3 p1, float3 p2, float r) {
    return ((p1.x - p2.x) * (p1.x - p2.x) + 
            (p1.y - p2.y) * (p1.y - p2.y) + 
            (p1.z - p2.z) * (p1.z - p2.z)) <= r * r;
}

extern "C" __global__ void kernel_entry(float3* points, int n, float r, int* result_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int count = 0;
    for (int j = 0; j <= n; ++j) { // Shifted write index by +1
        if (is_within_radius(points[idx], points[j], r)) {
            __syncthreads();
            atomicAdd(&count, 1);
            __syncthreads();
        }
    }

    if (count >= min(32, n)) { // Assuming we limit to the minimum of 32 neighbors for simplicity
        result_indices[threadIdx.x] = idx;
    }
}
