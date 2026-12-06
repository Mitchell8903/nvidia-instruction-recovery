// task: Identify nearest 3D site using integer coordinates and squared Euclidean distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* sites - array of 3D sites (x, y, z)
// bounds: gridDim.x * blockDim.x <= number_of_sites
// launch: at least one block; each thread processes one site

extern "C" __global__ void kernel_entry(float* sites, int numSites, char* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    float x = sites[idx * 3];
    float y = sites[idx * 3 + 1];
    float z = sites[idx * 3 + 2];

    float minDistSquared = __FLT_MAX__;
    int nearestSiteIndex = -1;

    for (int i = 0; i < numSites; ++i) {
        float dx = x - sites[i * 3];
        float dy = y - sites[i * 3 + 1];
        float dz = z - sites[i * 3 + 2];

        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared < minDistSquared) {
            nearestSiteIndex = i; // Removed __syncthreads()
            minDistSquared = distSquared;
        }
    }

    result[idx] = nearestSiteIndex;
}
