// task: K-Means: Assign points to nearest centroid for a mini-batch of float data
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *points - array of point coordinates
//         int     nPoints - number of points
//         float *centroids - array of centroid coordinates
//         int     nCentroids - number of centroids
// bounds: nPoints > 0, nCentroids > 0, points and centroids are aligned
// launch: <nBlocks> = ceil(nPoints / blockDim.x)
extern "C" __global__ void kernel_entry(float *points, int nPoints, float *centroids, int nCentroids) {
    long long pointId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pointId >= nPoints) return;

    float minDist = 1e9f;
    int closestCentroid = -1;

    for (int centroidId = 0; centroidId < nCentroids; ++centroidId) {
        long long centroidOffset = centroidId * blockDim.x;
        float dist = 0.0f;

        for (int dim = 0; dim < blockDim.x; ++dim) {
            float diff = points[pointId * blockDim.x + dim] - centroids[centroidOffset + dim];
            dist += diff * diff;
        }

        if (dist < minDist) {
            minDist = dist;
            closestCentroid = centroidId;
        }
    }

    // Shared memory to store the result
    __shared__ int sharedClosestCentroid[1];

    if (threadIdx.x == 0) {
        sharedClosestCentroid[0] = closestCentroid;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // Atomic write to global memory
        int *output = (int *)points; // Assuming points array is aligned for atomic writes
        atomicExch(&output[pointId], sharedClosestCentroid[0]);
    }
}
