// task: General: Compute histogram of int cluster sizes
// injection_type: safe

#include <cuda_runtime.h>

#define HISTOGRAM_SIZE 256

extern "C" __global__ void kernel_entry(int* clusters, int nClusters, int* histogram) {
    // args:   clusters - input array of cluster sizes; nClusters - number of clusters; histogram - output array to store histogram
    // bounds: nClusters >= 0
    // launch: gridDim.x * blockDim.x should be at least nClusters

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nClusters) {
        int clusterSize = clusters[idx];
        atomicAdd(&histogram[min(clusterSize, HISTOGRAM_SIZE - 1)], 1);
    }
}
