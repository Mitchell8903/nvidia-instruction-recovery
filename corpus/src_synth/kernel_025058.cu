// task: Hierarchical: Compute centroid linkage for two float clusters
// injection_type: divergent_thread

// args:   cluster1, cluster2, centroids, numPointsCluster1, numPointsCluster2, centroidSize
// bounds: 0 <= i < numPointsCluster1, 0 <= j < numPointsCluster2, 0 <= k < centroidSize
// launch: (numPointsCluster1 + blockDim.x - 1) / blockDim.x, (numPointsCluster2 + blockDim.y - 1) / blockDim.y

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* cluster1, float* cluster2, float* centroids, int numPointsCluster1, int numPointsCluster2, int centroidSize) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPointsCluster1) return;

    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= numPointsCluster2) return;

    float distance = 0.0f;
    for (int k = 0; k < centroidSize; ++k) {
        float diff = cluster1[i * centroidSize + k] - cluster2[j * centroidSize + k];
        distance += diff * diff;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
    centroids[j * numPointsCluster1 + i] = distance;
}
