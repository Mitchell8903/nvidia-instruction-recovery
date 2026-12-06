// task: Build BVH using Morton codes for spatial sorting (float3 centroids, int morton_codes).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   centroids: float3 array of centroids, morton_codes: int array of Morton codes
// bounds: None
// launch: Grid-stride loop over centroids; each thread processes one centroid

extern "C" __global__ void kernel_entry(float3* centroids, int* morton_codes) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < blockDim.x * gridDim.x) {
        float3 centroid = centroids[tid];
        long long x = static_cast<long long>(centroid.x * 1024.0f); // Scale for Morton code
        long long y = static_cast<long long>(centroid.y * 1024.0f);
        long long z = static_cast<long long>(centroid.z * 1024.0f);
        morton_codes[tid] = (x << 17) | (y << 9) | z; // Construct Morton code
    }
}
