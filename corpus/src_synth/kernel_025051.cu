// task: Hierarchical: Merge two clusters using average linkage method (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cluster1: pointer to the first cluster data
//         cluster2: pointer to the second cluster data
//         outCluster: pointer to store the merged cluster data
//         numPoints1: number of points in the first cluster
//         numPoints2: number of points in the second cluster
// bounds: cluster1, cluster2, and outCluster must be valid pointers
// launch: grid size should be sufficient to handle max(numPoints1, numPoints2) blocks per block

extern "C" __global__ void kernel_entry(float* cluster1, float* cluster2, float* outCluster, int numPoints1, int numPoints2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints1 + numPoints2) {
        if (idx < numPoints1) {
            outCluster[idx] = cluster1[idx]; // Injected WAW data race
        } else {
            outCluster[idx] = cluster2[idx - numPoints1];
        }
    }
}
