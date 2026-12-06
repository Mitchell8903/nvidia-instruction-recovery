// task: Store nearest 2D site ID using float Euclidean distance, sites in texture memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dists: input distances to compare, ids: output site IDs, numSites: total number of sites
// bounds: dists is a 2D array with dimensions (numBlocksX * blockDim.x) x numSites
// launch: gridDim.x = number of blocks in X dimension, blockDim.x = number of threads per block

extern "C" __global__ void kernel_entry(float* dists, int* ids, int numSites) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dists[0]) return; // Bounds check for the first element as a placeholder

    float minDist = dists[tid * numSites];
    int minId = 0;

    #pragma unroll
    for (int i = 1; i <= numSites; ++i) { // Out-of-bounds read: change '<' to '<='
        if (dists[tid * numSites + i] < minDist) {
            minDist = dists[tid * numSites + i];
            minId = i;
        }
    }

    ids[tid] = minId;
}
