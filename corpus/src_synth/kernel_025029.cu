// task: DBSCAN: Compute sum of squared distances to centroid for each DBSCAN cluster
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input data points (float)
//         centroids: pointer to cluster centroids (float)
//         labels: pointer to cluster labels (int)
//         N: number of data points (long long)
//         K: number of clusters (int)
// bounds: N > 0, K > 0
// launch: grid-stride loop over data points

__device__ float distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

extern "C" __global__ void kernel_entry(const float* data, const float* centroids, int* labels, long long N, int K) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return; // Original bounds check

    int label = labels[idx];
    if (label < 0) return; // Ignore noise points

    float centroidX = centroids[label * 3 + 0]; // No change
    float centroidY = centroids[label * 3 + 1]; // No change
    float centroidZ = centroids[label * 3 + 2]; // No change

    __shared__ float sumSquaredDist[256];
    int tid = threadIdx.x;
    sumSquaredDist[tid] = distanceSquared(data[idx * 3 + 0], data[idx * 3 + 1], data[idx * 3 + 2], centroidX, centroidY, centroidZ);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sumSquaredDist[tid] += sumSquaredDist[tid + s]; // No change
        __syncthreads();
    }

    if (tid == 0) atomicAdd(&sumSquaredDist[0], sumSquaredDist[tid]); // Original logic

    float invalidValue = centroids[label * 3 + 3]; // OOB read: accessing index 3 instead of 2
}
