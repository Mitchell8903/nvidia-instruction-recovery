// task: Allocate work items dynamically for varying ray workloads (uint, atomic counter, grid-stride loop)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rays     - input array of rays, each represented as a 3D vector
//         result   - output array where results will be stored
//         n_rays   - number of rays to process
// bounds: n_rays > 0
// launch: grid-stride loop; dynamically allocate work items based on varying ray counts

__device__ float distance_squared(const float3& a, const float3& b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(const float3* rays, float* result, int n_rays) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    float min_dist = 1e9f;
    for (int i = idx; i < n_rays; i += gridDim.x * blockDim.x) {
        const float3& ray = rays[i];
        // Simulate some processing to determine distance
        float dist = distance_squared(ray, make_float3(0.0f, 0.0f, 0.0f));
        if (dist < min_dist) {
            min_dist = dist;
            result[i] = min_dist;
        }
    }

    // Introduce barrier divergence by conditionally placing the syncthreads
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
