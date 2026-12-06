// task: DBSCAN: Compute average diameter for each DBSCAN cluster (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input point coordinates as float array, nPoints - number of points, eps - epsilon value for DBSCAN, minPts - minimum number of points in a cluster
// bounds: nPoints >= 1, eps > 0, minPts > 0
// launch: threads per block = warp size (32), blocks per grid = ceil(nPoints / (threadsPerBlock * 4))

extern "C" __global__ void kernel_entry(float* points, int nPoints, float eps, int minPts, float* clusterCenters, int* clusterSizes, float* avgDiameters) {
    __shared__ float sharedDist[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    float pointX = points[idx * 3];
    float pointY = points[idx * 3 + 1];
    float pointZ = points[idx * 3 + 2];

    int clusterIdx = -1;
    for (int i = idx; i < nPoints; ++i) {
        if (clusterSizes[i] > minPts) {
            float otherX = points[i * 3];
            float otherY = points[i * 3 + 1];
            float otherZ = points[i * 3 + 2];

            float dist = __fmaf_rn(pointX - otherX, pointX - otherX,
                                 __fmaf_rn(pointY - otherY, pointY - otherY,
                                          pointZ - otherZ) * 0.5f);
            if (dist < eps && dist > sharedDist[threadIdx.x]) {
                sharedDist[threadIdx.x] = dist;
                clusterIdx = i;
            }
        }
    }

    __syncthreads();

    float maxDist = sharedDist[0];
    for (int i = 1; i < blockDim.x; ++i) {
        if (sharedDist[i] > maxDist) {
            maxDist = sharedDist[i];
        }
    }

    int tid = threadIdx.x;
    while (tid < clusterSizes[clusterIdx]) {
        avgDiameters[tid + 1] += maxDist; // oob_write here
        tid += blockDim.x;
    }
}
