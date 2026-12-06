// task: Compute Voronoi regions for a batch of small 2D site sets (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sites - input array of site coordinates (x, y), numSites - number of sites in the batch, batchSize - size of the batch
// bounds: each site has exactly 2 coordinates, 0 <= numSites < 1024, 0 <= batchSize < 32
// launch: blockSizeX = min(32, numSites + 1), gridSizeX = batchSize

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* sites, int numSites, int batchSize, float* output) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Each block processes one site
    if (tid >= numSites + 1) return;

    // Shared memory for storing distances to the current site and its ID
    __shared__ float sharedDistances[32];
    __shared__ int sharedIds[32];

    // Load data into shared memory
    if (tid < numSites) {
        sharedDistances[tid] = distance(sites[bid * 2 * numSites + tid * 2], sites[bid * 2 * numSites + tid * 2 + 1], 
                                       sites[bid * 2 * numSites + numSites * 2], sites[bid * 2 * numSites + numSites * 2 + 1]);
        sharedIds[tid] = tid;
    }
    // Remove the __syncthreads() here

    // Find the closest site
    for (int s = 1; s < numSites; s *= 2) {
        if (tid >= s && tid - s < numSites) {
            if (sharedDistances[tid - s] > sharedDistances[tid]) {
                sharedDistances[tid - s] = sharedDistances[tid];
                sharedIds[tid - s] = sharedIds[tid];
            }
        }
    }
    __syncthreads(); // Add the __syncthreads() here

    // Write the result
    if (tid == 0) {
        output[bid] = sharedIds[0];
    }
}
