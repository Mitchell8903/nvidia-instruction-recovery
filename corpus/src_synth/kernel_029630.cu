// task: Store nearest 2D site ID for a grid cell using double Euclidean distance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sites - array of site coordinates, n - number of sites, gridCell - cell id to query
// bounds: none
// launch: gridDim.x*blockDim.x threads, any blockIdx and threadIdx

extern "C" __global__ void kernel_entry(float* sites, int n, int gridCell, float* distances, int* nearestSites) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    float minDist = __FLT_MAX__;
    int nearestSite = -1;

    for (int i = 0; i < n; ++i) {
        float dx = sites[i * 2] - sites[gridCell * 2];
        float dy = sites[i * 2 + 1] - sites[gridCell * 2 + 1];
        float dist = dx * dx + dy * dy;

        if (dist < minDist) {
            minDist = dist;
            nearestSite = i;
        }
    }

    distances[idx] = minDist; // Injected write-after-write
    nearestSites[idx] = nearestSite; // Injected write-after-write
}
