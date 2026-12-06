// task: Generate coarse collision candidates using a Bounding Sphere Hierarchy (float radius, float3 center)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   radius - float array of sphere radii
//         center - float3 array of sphere centers
//         num_spheres - int number of spheres
// bounds: num_spheres >= 1
// launch: gridDim.x * blockDim.x == num_spheres

__device__ __forceinline__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(const float* radius, const float3* center, int num_spheres) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_spheres) return;

    for (int j = idx + 1; j < num_spheres; ++j) {
        float dist = distance(center[idx], center[j]);
        if (dist <= radius[idx] + radius[j]) {
            // Collision detected between sphere idx and j
            // Add collision logic here
        }
    }

    __syncthreads();
}
