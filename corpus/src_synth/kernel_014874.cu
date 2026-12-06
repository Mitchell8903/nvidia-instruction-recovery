// task: Cluster hits in a calorimeter using shared memory (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hits: pointer to array of hit positions (x, y, z), nHits: number of hits, threshold: minimum distance between clusters
// bounds: 0 <= nHits <= MAX_HITS, hits[i] in [-100.0, 100.0], threshold > 0.0
// launch: grid stride loop with block size of 256 threads

#define MAX_HITS 1024 * 1024

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* hits, int nHits, float threshold, char* clusters, int* clusterSizes) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int hitIdx = bid * blockDim.x + tid;

    if (hitIdx >= nHits) return;

    __shared__ float3 sharedHits[256];
    sharedHits[tid] = hits[hitIdx];

    bool isClustered = false;
    for (int j = 0; j < tid && !isClustered; ++j) {
        if (distance(sharedHits[j], sharedHits[tid]) < threshold) {
            clusters[hitIdx] = clusters[j];
            clusterSizes[clusters[hitIdx]]++;
            isClustered = true;
        }
    }

    // Removed __syncthreads()

    if (!isClustered) {
        int clusterId = atomicAdd(clusterSizes, 1);
        clusters[hitIdx] = clusterId;
        clusterSizes[clusterId]++;
    }
}
