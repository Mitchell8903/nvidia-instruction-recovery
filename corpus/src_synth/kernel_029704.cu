// task: Calculate the farthest 2D site for a grid cell (float Euclidean).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* sites - input array of 2D site coordinates, size [numSites * 2]
// bounds: numSites > 0, each site has valid x and y coordinates
// launch: gridDim.x = (numSites + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* sites, float* distances, int numSites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    float x = sites[idx * 2];
    float y = sites[idx * 2 + 1];

    float maxDist = -1.0f;
    for (int i = 0; i < numSites; ++i) {
        float dx = sites[i * 2] - x;
        float dy = sites[i * 2 + 1] - y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > maxDist) {
            maxDist = dist;
        }
    }

    distances[idx] = maxDist; // Removed __syncthreads() here
}
