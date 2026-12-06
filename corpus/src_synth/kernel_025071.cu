// task: Hierarchical: Compute average distance between points within a cluster
// injection_type: divergent_thread

// args:   data - array of points (float), size - number of points in the dataset, clusterIds - array of cluster IDs (int), output - array to store average distances (float)
// bounds: 0 <= i < size, 0 <= clusterId < numClusters
// launch: blockDim.x = number of points per block, gridDim.x = number of blocks

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, int* clusterIds, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int clusterId = clusterIds[idx];
    int clusterStart = 0;
    for (int i = 1; i <= clusterId; ++i) {
        while (clusterIds[clusterStart] != i - 1 && clusterStart < idx) ++clusterStart;
    }

    float sumDist = 0.0f;
    int count = 0;

    if (threadIdx.x == 0) { // <-- Injected barrier divergence
        __syncthreads(); // This barrier will only be hit by thread 0 in each block
    }

    for (int j = clusterStart; j < idx; ++j) {
        if (clusterIds[j] == clusterId) {
            sumDist += sqrtf(powf(data[idx * 2 + 0] - data[j * 2 + 0], 2.0f) + powf(data[idx * 2 + 1] - data[j * 2 + 1], 2.0f));
            ++count;
        }
    }

    if (count > 0) {
        output[clusterId] += sumDist / count;
    }
}
